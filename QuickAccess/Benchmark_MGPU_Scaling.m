%% GPU-only scaling benchmark: Bone R512 and R1200
clearvars; clc;
addpath('../'); addpath('../src/'); addpath('../src/MEXfuncs/');
mgpuMexName = 'Solving_MGPCG_MGPU_local';
solverData = struct();
sharedSolutionTolerance = 1e-8;
numRepeats = 3;
numWarmups = 1;
% The same multi-GPU MEX is used for every configuration.
% Set the minimum to 2 if the MEX or hierarchy builder cannot handle one GPU.
% Large cases that exceed available memory are recorded as failed.
configs = [512 1; 512 2; 512 3; 512 4; ...
           1200 1; 1200 2; 1200 3; 1200 4];
numTests = size(configs,1);
results = table(configs(:,1),configs(:,2), ...
    'VariableNames',{'Resolution','NumGPUs'});
fields = {'NumElements','NumDOFs','DOFsPerGPU','MultigridLevels', ...
    'VoxelTimeSeconds','SetupTimeSeconds','StencilTimeSeconds', ...
    'HierarchyTimeSeconds','GPUTimeSeconds','MinGPUTimeSeconds', ...
    'MaxGPUTimeSeconds','GPUIterations','SecondsPerIteration', ...
    'GPUReportedRelres','SharedNodeRelativeMismatch','Tolerance', ...
    'MaxOwnedDOFsPerGPU','MinOwnedDOFsPerGPU','StrongSpeedup', ...
    'StrongEfficiency','StrongBaselineGPUs'};
for k=1:numel(fields), results.(fields{k})=nan(numTests,1); end
results.Status = repmat("Not run",numTests,1);
results.Error = strings(numTests,1);
results.RunTimes = cell(numTests,1);
outPath = '../out/';
if ~exist(outPath,'dir'), mkdir(outPath); end
for testIndex=1:numTests
    resolution=configs(testIndex,1);
    numGPUs=configs(testIndex,2);
    try
    fprintf('\n\n');
    fprintf('############################################################\n');
    fprintf('Testing Bone at resolution %d\n', resolution);
    fprintf('Configuration %d of %d\n', testIndex, numTests);
    fprintf('############################################################\n');
    % Reset all data from the previous resolution.
    clear global;
    Data_GlobalVariables;
    global meshHierarchy_;
    global F_;
    global U_;
    global tol_;
    global maxIT_;
    global weightFactorJacobi_;
    outPath_ = '../out/';
    if ~exist(outPath_, 'dir')
        mkdir(outPath_);
    end
    %% 1. Data loading
    fprintf('\n--- Loading Bone R%d ---\n', resolution);
    tStart = tic;
    IO_LoadBuiltInDatasets('Bone', resolution, numGPUs);
    voxelTime = toc(tStart);
    fprintf('Prepare Voxel Model Costs: %10.3g s\n', voxelTime);
    %% 2. Setup FEA
    fprintf('\n--- Setting up FEA ---\n');
    tStart = tic;
    FEA_ApplyBoundaryCondition();
    FEA_SetupVoxelBased(numGPUs);
    densityField = ones( ...
        meshHierarchy_(1).numElements, ...
        1);
    meshHierarchy_(1).eleModulus = ...
        TopOpti_MaterialInterpolationSIMP( ...
            densityField(:));
    setupTime = toc(tStart);
    fprintf('Setup FEA Costs: %10.3g s\n', setupTime);
    clear densityField;
    %% 3. Assemble computing stencil
    fprintf('\n--- Assembling computing stencil ---\n');
    tStart = tic;
    Solving_AssembleFEAstencil();
    stencilTime = toc(tStart);
    fprintf( ...
        'Assemble Computing Stencil Costs: %10.3g s\n', ...
        stencilTime);
    %% 4. Build and validate the MULTI-GPU hierarchy
    fprintf('\n====================================================\n');
    fprintf('CUDA MULTI-GPU MGPCG: Bone R%d, %d GPUs\n', ...
        resolution, numGPUs);
    fprintf('====================================================\n');
    % The hierarchy builder does NOT partition an unpartitioned mesh.
    % Every multigrid level must already have numGPUs partition entries.
    for level = 1:numel(meshHierarchy_)
        if ~isfield(meshHierarchy_(level), 'partitions') || ...
                ~iscell(meshHierarchy_(level).partitions) || ...
                numel(meshHierarchy_(level).partitions) ~= numGPUs
            error(['meshHierarchy_(%d).partitions must be a cell array ' ...
                   'with %d entries. Partition every multigrid level ' ...
                   'before running the MGPU validation.'], level, numGPUs);
        end
    end
    % The original CPU validation uses fixedDOFs (not fixedDOFIds).
    % Keep those same constraints when constructing the MGPU partitions.
    solverDataThisTest = solverData;
    if (~isfield(solverDataThisTest, 'fixedDOFIds') || ...
            isempty(solverDataThisTest.fixedDOFIds)) && ...
            isfield(meshHierarchy_(1), 'fixedDOFs')
        fineFixed = meshHierarchy_(1).fixedDOFs(:);
        if islogical(fineFixed)
            assert(numel(fineFixed) == double(meshHierarchy_(1).numDOFs), ...
                'Finest fixedDOFs logical mask has an incorrect length.');
            fineFixed = find(fineFixed);
        end
        fineFixed = double(fineFixed(:));
        assert(all(isfinite(fineFixed) & fineFixed == floor(fineFixed) & ...
                   fineFixed >= 1 & fineFixed <= double(meshHierarchy_(1).numDOFs)), ...
            'Invalid finest-level fixed DOF indices.');
        solverDataThisTest.fixedDOFIds = int32(fineFixed);
    end
    hierarchyTimer = tic;
    %% 4a. Preserve the CPU hierarchy; adapt spans only for the GPU builder.
    % The MATLAB mesh stores the transition span on the DESTINATION level:
    % [0, 4, 2] for the current Bone hierarchy. The GPU builder expects
    % the span on the SOURCE level: [4, 2].
    gpuMeshHierarchy = meshHierarchy_;
    numLevels = numel(meshHierarchy_);
    fprintf('\n--- Multigrid transition span widths ---\n');
    for level = 1:numLevels-1
        span = double(meshHierarchy_(level+1).spanWidth);
        assert(isscalar(span) && isfinite(span) && ...
               span >= 1 && span == floor(span), ...
               'Invalid transition span from level %d to %d.', level, level+1);
        gpuMeshHierarchy(level).spanWidth = span;
        fprintf('Level %d -> %d: spanWidth = %d\n', level, level+1, span);
    end
    %% 4b. Use exactly the Jacobi damping from the CPU V-cycle.
    assert(isnumeric(weightFactorJacobi_) && isreal(weightFactorJacobi_) && ...
           isscalar(weightFactorJacobi_) && isfinite(weightFactorJacobi_) && ...
           weightFactorJacobi_ > 0, ...
           'Global weightFactorJacobi_ is not initialized correctly.');
    solverDataThisTest.jacobiOmega = double(weightFactorJacobi_);
    fprintf('Using CPU Jacobi omega = %.6f\n', solverDataThisTest.jacobiOmega);
    %% 4c. Match the coarsest reduced stiffness matrix to its free DOFs.
    coarse = meshHierarchy_(end);
    assert(isfield(coarse, 'Kfree') && ~isempty(coarse.Kfree), ...
        'Coarsest Kfree was not assembled.');
    assert(isfield(coarse, 'freeDOFs') && ~isempty(coarse.freeDOFs), ...
        'Coarsest freeDOFs are missing.');
    Kfree = coarse.Kfree;  % Already sparse double in the CPU stencil assembly.
    nTotal = double(coarse.numDOFs);
    nMatrix = size(Kfree, 1);
    assert(issparse(Kfree) && isa(Kfree, 'double') && isreal(Kfree) && ...
           size(Kfree,2) == nMatrix, ...
           'Coarsest Kfree must be square, real, sparse double.');
    assert(all(isfinite(nonzeros(Kfree))), ...
        'Coarsest Kfree contains NaN or Inf.');
    fprintf('\n--- Coarsest matrix diagnostics ---\n');
    fprintf('Total coarse DOFs: %d\n', nTotal);
    fprintf('Current freeDOFs count: %d\n', numel(coarse.freeDOFs));
    fprintf('Kfree dimensions: %d x %d\n', nMatrix, nMatrix);
    % The CPU hierarchy represents freeDOFs and fixedDOFs as logical
    % masks. Convert them into 1-based indices for the cuDSS/MEX interface.
    % Never replace the original CPU masks with an index vector.
    if islogical(coarse.freeDOFs)
        assert(numel(coarse.freeDOFs) == nTotal, ...
            'Coarsest freeDOFs logical mask has an invalid length.');
        free = find(coarse.freeDOFs(:));
        mappingSource = 'logical freeDOFs mask';
    elseif isfield(coarse, 'KfreeDOFIds') && ...
            numel(coarse.KfreeDOFIds) == nMatrix
        free = double(coarse.KfreeDOFIds(:));
        mappingSource = 'KfreeDOFIds saved during assembly';
    elseif numel(coarse.freeDOFs) == nMatrix
        free = double(coarse.freeDOFs(:));
        mappingSource = 'freeDOFs index vector';
    elseif isfield(coarse, 'fixedDOFs') && ~isempty(coarse.fixedDOFs)
        fixedRaw = coarse.fixedDOFs(:);
        if islogical(fixedRaw)
            assert(numel(fixedRaw) == nTotal, ...
                'Coarsest fixedDOFs logical mask has an invalid length.');
            free = find(~fixedRaw);
        else
            fixed = unique(double(fixedRaw));
            assert(all(isfinite(fixed) & fixed == floor(fixed) & ...
                       fixed >= 1 & fixed <= nTotal), ...
                'Invalid coarsest fixed DOF indices.');
            free = setdiff((1:nTotal)', fixed);
        end
        mappingSource = 'complement of fixedDOFs';
    else
        error(['Could not recover the coarsest free DOF indices. ' ...
               'Save the exact mapping during assembly.']);
    end
    free = double(free(:));
    assert(numel(free) == nMatrix && ...
           numel(unique(free)) == nMatrix && ...
           all(isfinite(free) & free == floor(free) & ...
               free >= 1 & free <= nTotal), ...
           'Recovered coarse free DOFs do not match Kfree.');
    % Check that both masks agree with the reduced matrix ordering.
    if isfield(coarse, 'fixedDOFs') && ~isempty(coarse.fixedDOFs)
        fixedRaw = coarse.fixedDOFs(:);
        if islogical(fixedRaw)
            assert(numel(fixedRaw) == nTotal, ...
                'Coarsest fixedDOFs mask length mismatch.');
            expectedFree = find(~fixedRaw);
        else
            fixed = unique(double(fixedRaw));
            assert(all(isfinite(fixed) & fixed == floor(fixed) & ...
                       fixed >= 1 & fixed <= nTotal), ...
                'Invalid coarsest fixed DOF indices.');
            expectedFree = setdiff((1:nTotal)', fixed);
        end
        assert(isequal(free, double(expectedFree(:))), ...
            ['Coarse freeDOFs do not match the complement of fixedDOFs. ' ...
             'Check boundary conditions and Kfree assembly ordering.']);
        fprintf('Coarsest fixed DOFs: %d\n', nTotal - numel(expectedFree));
    end
    solverDataThisTest.coarseKFree = Kfree;
    solverDataThisTest.coarseFreeDOFIds = int32(free);
    fprintf('Free DOF mapping source: %s\n', mappingSource);
    fprintf('Validated coarse free DOFs: %d\n', numel(free));
    fprintf('Coarsest matrix NNZ: %d\n', nnz(Kfree));
    H_ = Build_GPU_Hierarchy_MGPU_2( ...
        gpuMeshHierarchy, numGPUs, solverDataThisTest);
    hierarchyTime = toc(hierarchyTimer);
    % MATLAB sparse vectors can still be class 'double'. MEX code uses
    % mxGetData as if these were DENSE arrays; make that explicit on all GPUs.
    H_.Ke = full(double(H_.Ke));
    for g = 1:numGPUs
        P = H_.partitions{g};
        P.eleModulus{1} = full(double(P.eleModulus{1}(:)));
        for level = 1:numel(meshHierarchy_)-1
            P.diagK{level} = full(double(P.diagK{level}(:)));
        end
        H_.partitions{g} = P;
    end
    validateMGPUHierarchy(H_, numGPUs, numel(meshHierarchy_), ...
        numel(meshHierarchy_(1).nodGridId));
    numLevels = numel(meshHierarchy_);
    globalFinestNodes = numel(meshHierarchy_(1).nodGridId);
    globalFinestDOFs = 3 * globalFinestNodes;
    globalCoarsestNodes = double(H_.globalCoarseNumNodes);
    assert(numel(F_) == globalFinestDOFs, ...
        'Global F_ must have 3 DOFs per active finest-level node.');
    U0 = zeros(size(F_), 'double');
    fprintf('\n--- Multi-GPU hierarchy information ---\n');
    fprintf('Resolution:                 %d\n', resolution);
    fprintf('GPUs:                       %d\n', numGPUs);
    fprintf('Multigrid levels:           %d\n', numLevels);
    fprintf('Global finest-level nodes:  %d\n', globalFinestNodes);
    fprintf('Global finest-level DOFs:   %d\n', globalFinestDOFs);
    fprintf('Global coarsest-level DOFs: %d\n', 3*globalCoarsestNodes);
    fprintf('Coarsest free DOFs:         %d\n', numel(H_.coarseFreeDOFIds));
    fprintf('Coarse matrix size:         %d x %d\n', ...
        size(H_.coarseKFree,1), size(H_.coarseKFree,2));
    fprintf('Coarse matrix nnz:          %d\n', nnz(H_.coarseKFree));
    fprintf('Jacobi omega:               %.6f\n', H_.jacobiOmega);
    fprintf('Hierarchy build time:       %.6f s\n', hierarchyTime);
    fprintf('\n  GPU      NormalNodes      Elements      HaloNodes      OwnedNodes\n');
    for g = 1:numGPUs
        P = H_.partitions{g};
        fprintf('  %3d      %11d      %8d      %9d      %10d\n', ...
            g, double(P.numNodes(1)), double(P.numElements(1)), ...
            double(P.numBufferNodes(1)), nnz(P.ownedNodeMask{1}));
    end
    assert(issparse(H_.coarseKFree), ...
        'H_.coarseKFree must remain sparse.');
    assert(size(H_.coarseKFree,1) == numel(H_.coarseFreeDOFIds) && ...
           size(H_.coarseKFree,2) == numel(H_.coarseFreeDOFIds), ...
        'coarseKFree size does not match coarseFreeDOFIds.');
    assert(all(isfinite(nonzeros(H_.coarseKFree))), ...
        'coarseKFree contains NaN or Inf.');
    %% 5. Prepare global vectors and validate MEX availability
    mexPath = which(mgpuMexName);
    if isempty(mexPath)
        error(['Multi-GPU MEX ''%s'' was not found. Compile the ' ...
               'multi-GPU CUDA solver under this name and add it to the path.'], ...
               mgpuMexName);
    end
    if ~endsWith(mexPath, ['.' mexext])
        error('MEX %s resolves to %s, not a compiled MEX binary.', ...
            mgpuMexName, mexPath);
    end
    % This MEX expects two GLOBAL double vectors. Its CUDA initializer
    % gathers the appropriate local entries using P.globalNodeIds{1}.
    F_ = full(double(F_(:)));
    U0 = full(double(U0(:)));
    assert(isreal(F_) && isreal(U0) && ...
           numel(F_) == globalFinestDOFs && ...
           numel(U0) == globalFinestDOFs && ...
           all(isfinite(F_)) && all(isfinite(U0)), ...
        'MEX expects equal-length finite real global double vectors.');
    fprintf('\nUsing multi-GPU CUDA MEX:\n%s\n', mexPath);
    %% 6. Multi-GPU CUDA solve and global reconstruction
    fprintf('\n--- Running CUDA MGPCG (%d GPUs) ---\n', numGPUs);
    % Five inputs: global b, tolerance, max iterations, global y0, H.
    % Optional fourth output verifies shared replicas before discarding them.
    % The MEX itself splits the vectors across GPUs and assembles a
    % global displacement vector using ownedNodeMask.
    fprintf('\n--- CUDA halo compatibility diagnostics ---\n');
    for g = 1:numGPUs
        P = H_.partitions{g};
        for l = 1:numLevels
            map = P.nodMapForward{l}(:);
            nNormal = double(P.numNodes(l));
            nHalo = double(P.numBufferNodes(l));
            fprintf(['GPU %d level %d: normal=%d, halo=%d, ' ...
                    'maxMap=%d, haloReferences=%d\n'], ...
                g-1, l, nNormal, nHalo, max(map), ...
                nnz(map > nNormal));
            assert(all(map >= 0 & map <= nNormal + nHalo), ...
                'GPU %d level %d has invalid halo indices.', g-1, l);
        end
    end
    %% 6. Warm-up and repeated GPU-only timing
    times = nan(numRepeats,1);
    iterations = nan(numRepeats,1);
    residuals = nan(numRepeats,1);
    mismatches = nan(numRepeats,1);
    for runIndex = 1:(numWarmups+numRepeats)
        gpuTimer = tic;
        [U_gpu_raw, gpuIterations, gpuReportedRelres, mexSharedMismatch] = ...
            feval(mgpuMexName,F_,tol_,maxIT_,U0,H_);
        elapsed = toc(gpuTimer);
        [U_gpu,sharedMismatch] = assembleMGPUOutput(U_gpu_raw,H_,globalFinestDOFs);
        if isnumeric(U_gpu_raw), sharedMismatch=mexSharedMismatch; end
        assert(all(isfinite(U_gpu)), 'Nonfinite GPU solution.');
        assert(isscalar(gpuIterations) && isfinite(gpuIterations) && ...
            gpuIterations>=0 && gpuIterations==floor(gpuIterations), 'Invalid iteration count.');
        assert(isscalar(gpuReportedRelres) && isfinite(gpuReportedRelres) && ...
            gpuReportedRelres>=0, 'Invalid reported residual.');
        assert(gpuReportedRelres<=tol_, 'Solver did not reach requested tolerance.');
        if numGPUs==1 && isnan(sharedMismatch), sharedMismatch=0; end
        assert(isscalar(sharedMismatch) && isfinite(sharedMismatch) && ...
            sharedMismatch>=0 && sharedMismatch<=max(sharedSolutionTolerance,10*tol_), ...
            'Invalid or excessive shared-node mismatch.');
        fprintf('Run %d: %.6f s, %d iterations, residual %.3e\n', ...
            runIndex,elapsed,gpuIterations,gpuReportedRelres);
        if runIndex>numWarmups
            j=runIndex-numWarmups;
            times(j)=elapsed; iterations(j)=gpuIterations;
            residuals(j)=gpuReportedRelres; mismatches(j)=sharedMismatch;
        end
        clear U_gpu_raw U_gpu;
    end
    i=testIndex;
    results.NumElements(i)=double(meshHierarchy_(1).numElements);
    results.NumDOFs(i)=globalFinestDOFs;
    results.DOFsPerGPU(i)=globalFinestDOFs/numGPUs;
    results.MultigridLevels(i)=numLevels;
    results.VoxelTimeSeconds(i)=voxelTime;
    results.SetupTimeSeconds(i)=setupTime;
    results.StencilTimeSeconds(i)=stencilTime;
    results.HierarchyTimeSeconds(i)=hierarchyTime;
    results.GPUTimeSeconds(i)=median(times);
    results.MinGPUTimeSeconds(i)=min(times);
    results.MaxGPUTimeSeconds(i)=max(times);
    results.GPUIterations(i)=median(iterations);
    results.SecondsPerIteration(i)=median(times./max(iterations,1));
    results.GPUReportedRelres(i)=max(residuals);
    results.SharedNodeRelativeMismatch(i)=max(mismatches);
    results.Tolerance(i)=tol_;
    owned=zeros(numGPUs,1);
    for g=1:numGPUs, owned(g)=3*nnz(H_.partitions{g}.ownedNodeMask{1}); end
    results.MaxOwnedDOFsPerGPU(i)=max(owned);
    results.MinOwnedDOFsPerGPU(i)=min(owned);
    results.RunTimes{i}=times;
    results.Status(i)="PASS";
    catch ME
        results.Status(testIndex)="FAIL";
        results.Error(testIndex)=string(ME.message);
        warning('R%d / %d GPUs failed: %s',resolution,numGPUs,ME.message);
    end
    clear H_ gpuMeshHierarchy solverDataThisTest coarse Kfree P U0 U_gpu_raw U_gpu;
    clear global;
    save(fullfile(outPath,'Bone_MGPU_Scaling.mat'),'results');
end
%% 7. Strong scaling (relative to smallest successful GPU count)
for r=unique(results.Resolution)'
    ids=find(results.Resolution==r & results.Status=="PASS");
    if isempty(ids), continue; end
    [p0,j]=min(results.NumGPUs(ids)); b=ids(j);
    results.StrongBaselineGPUs(ids)=p0;
    results.StrongSpeedup(ids)=results.GPUTimeSeconds(b)./results.GPUTimeSeconds(ids);
    results.StrongEfficiency(ids)=results.StrongSpeedup(ids)./(results.NumGPUs(ids)/p0);
end
%% 8. Weak scaling: choose closest workload-per-GPU pair across resolutions
% A pair is a weak-scaling measurement only if workload mismatch <= 10%.
% Otherwise report it explicitly as an unmatched cross-size comparison.
weakTolerance=0.10;
small=find(results.Resolution==512 & results.Status=="PASS");
large=find(results.Resolution==1200 & results.Status=="PASS");
weakScaling=table(); best=inf; pair=[];
for a=small'
    for b=large'
        if results.NumGPUs(b)<=results.NumGPUs(a), continue; end
        ratio=results.DOFsPerGPU(b)/results.DOFsPerGPU(a);
        if abs(log(ratio))<best, best=abs(log(ratio)); pair=[a b]; end
    end
end
if ~isempty(pair)
    a=pair(1); b=pair(2);
    ratio=results.DOFsPerGPU(b)/results.DOFsPerGPU(a);
    matched=abs(ratio-1)<=weakTolerance;
    runtimeRatio=results.GPUTimeSeconds(a)/results.GPUTimeSeconds(b);
    efficiency=NaN;
    if matched, efficiency=runtimeRatio; end
    weakScaling=table(results.Resolution(a),results.Resolution(b), ...
        results.NumGPUs(a),results.NumGPUs(b),results.DOFsPerGPU(a), ...
        results.DOFsPerGPU(b),ratio,matched,runtimeRatio,efficiency, ...
        runtimeRatio*ratio, 'VariableNames',{'SmallResolution','LargeResolution', ...
        'SmallGPUs','LargeGPUs','SmallDOFsPerGPU','LargeDOFsPerGPU', ...
        'WorkloadRatio','MatchedWeakScaling','RuntimeRatio','WeakEfficiency', ...
        'PerGPUThroughputRatio'});
    if ~matched, warning('No matched weak-scaling pair: closest workload ratio %.3f.',ratio); end
else
    warning('No successful cross-resolution pair with increasing GPU count.');
end
%% 9. Save results and strong-scaling plots
save(fullfile(outPath,'Bone_MGPU_Scaling.mat'),'results','weakScaling','configs','numRepeats','numWarmups');
csvResults=removevars(results,'RunTimes');
writetable(csvResults,fullfile(outPath,'Bone_MGPU_StrongScaling.csv'));
if ~isempty(weakScaling), writetable(weakScaling,fullfile(outPath,'Bone_MGPU_WeakScaling.csv')); end
disp(csvResults); disp(weakScaling);
figure('Name','Strong scaling'); tiledlayout(1,2);
nexttile; hold on; grid on;
for r=unique(results.Resolution)'
    ids=results.Resolution==r & results.Status=="PASS";
    if any(ids), plot(results.NumGPUs(ids),results.GPUTimeSeconds(ids),'-o','DisplayName',sprintf('R%d',r)); end
end
xlabel('GPUs'); ylabel('Median MEX runtime (s)'); legend('show'); xticks(1:4);
nexttile; hold on; grid on;
for r=unique(results.Resolution)'
    ids=results.Resolution==r & results.Status=="PASS";
    if any(ids), plot(results.NumGPUs(ids),results.StrongEfficiency(ids),'-o','DisplayName',sprintf('R%d',r)); end
end
yline(1,'--','Ideal'); xlabel('GPUs'); ylabel('Strong scaling efficiency'); legend('show'); xticks(1:4);
savefig(fullfile(outPath,'Bone_MGPU_StrongScaling.fig'));
%% Local validation functions (MATLAB R2016b or newer supports script functions).
function validateMGPUHierarchy(H, numGPUs, numLevels, globalFinestNodes)
% Validate information that both the local-vector splitter and the current
% multi-GPU CUDA hierarchy parser rely upon.
    assert(isstruct(H) && isscalar(H) && ...
           isfield(H,'partitions') && iscell(H.partitions) && ...
           numel(H.partitions)==numGPUs, ...
        'MGPU hierarchy must have H.partitions{1:numGPUs}.');
    allOwned = [];
    allCoarse = [];
    for g = 1:numGPUs
        P = H.partitions{g};
        assert(double(P.numLevels)==numLevels, ...
            'Incorrect number of levels on GPU %d.',g);
        assert(numel(P.globalNodeIds)==numLevels, ...
            'Missing level-global node IDs on GPU %d.',g);
        assert(numel(P.ownedNodeMask)==numLevels, ...
            'Missing ownedNodeMask on GPU %d.',g);
        assert(numel(P.numBufferNodes)==numLevels, ...
            'Missing halo counts on GPU %d.',g);
        for level = 1:numLevels
            ids = double(P.globalNodeIds{level}(:));
            n = double(P.numNodes(level));
            assert(numel(ids)==n && numel(unique(ids))==n, ...
                'GPU %d level %d normal node IDs are invalid.',g,level);
            assert(numel(P.nodGridId{level})==n, ...
                'GPU %d level %d nodGridId size mismatch.',g,level);
            assert(numel(P.ownedNodeMask{level})==n, ...
                'GPU %d level %d owned mask size mismatch.',g,level);
            assert(double(P.numDOFs(level)) == 3*n, ...
                'GPU %d level %d DOF count mismatch.',g,level);
            assert(all(P.nodMapForward{level}(:)>=0) && ...
                   all(double(P.nodMapForward{level}(:)) <= ...
                       n + double(P.numBufferNodes(level))), ...
                'GPU %d level %d node mapping exceeds halo storage.',g,level);
        end
        fineIds = double(P.globalNodeIds{1}(:));
        owned = logical(P.ownedNodeMask{1}(:));
        allOwned = [allOwned; fineIds(owned)]; %#ok<AGROW>
        % Replicated coarse interface nodes are allowed; only owners count.
        coarseIds = double(P.globalNodeIds{end}(:));
        coarseOwned = logical(P.ownedNodeMask{end}(:));
        assert(numel(coarseIds) == numel(coarseOwned), ...
            'GPU %d coarse ownedNodeMask length mismatch.', g);
        allCoarse = [allCoarse; coarseIds(coarseOwned)]; %#ok<AGROW>
    end
    assert(all(allOwned>=1 & allOwned<=globalFinestNodes), ...
        'Finest ownership references out-of-range global nodes.');
    counts = accumarray(allOwned, 1, [globalFinestNodes,1]);
    assert(all(counts==1), ...
        'Every global finest-level node must have exactly one GPU owner.');
    nCoarse = double(H.globalCoarseNumNodes);
    assert(all(allCoarse>=1 & allCoarse<=nCoarse), ...
        'Coarsest owned global-node IDs are out of range.');
    counts = accumarray(allCoarse, 1, [nCoarse,1]);
    assert(all(counts==1), ...
        'Every global coarse node must be owned by exactly one GPU.');
    for g = 1:numGPUs-1
        a = H.partitions{g};
        b = H.partitions{g+1};
        assert(isequal(a.rightInterfaceSendLocal(:), ...
                       b.leftInterfaceSendDestLocal(:)) && ...
               isequal(a.rightInterfaceSendDestLocal(:), ...
                       b.leftInterfaceSendLocal(:)), ...
            'Finest right/left interface mappings mismatch at GPUs %d/%d.', ...
            g,g+1);
        for level = 1:numLevels
            assert(numel(a.rightHaloSendLocal{level}) == ...
                   numel(a.rightHaloSendDestLocal{level}) && ...
                   numel(b.leftHaloSendLocal{level}) == ...
                   numel(b.leftHaloSendDestLocal{level}), ...
                'Halo send-index/destination-index lengths disagree.');
        end
    end
    % Receiver halo destinations must occupy every appended storage slot
    % exactly once: [normal nodes | incoming halo nodes].
    for level = 1:numLevels
        for g = 1:numGPUs
            nNormal = double(H.partitions{g}.numNodes(level));
            nBuffer = double(H.partitions{g}.numBufferNodes(level));
            incomingDest = zeros(0,1);
            if g>1
                L = H.partitions{g-1};
                send = double(L.rightHaloSendLocal{level}(:));
                dest = double(L.rightHaloSendDestLocal{level}(:));
                assert(numel(send)==numel(dest) && ...
                       all(send>=1 & send<=double(L.numNodes(level))), ...
                    'GPU %d right halo indices are invalid at level %d.',g-1,level);
                incomingDest = [incomingDest; dest]; %#ok<AGROW>
            end
            if g<numGPUs
                R = H.partitions{g+1};
                send = double(R.leftHaloSendLocal{level}(:));
                dest = double(R.leftHaloSendDestLocal{level}(:));
                assert(numel(send)==numel(dest) && ...
                       all(send>=1 & send<=double(R.numNodes(level))), ...
                    'GPU %d left halo indices are invalid at level %d.',g+1,level);
                incomingDest = [incomingDest; dest]; %#ok<AGROW>
            end
            expectedDest = (nNormal + (1:nBuffer))';
            assert(isequal(sort(incomingDest), expectedDest), ...
                'GPU %d level %d halo destinations do not fill appended slots.', ...
                g, level);
        end
    end
end
function [U, maxSharedRelativeMismatch] = assembleMGPUOutput(Uraw, H, globalDOFs)
% Return a full global displacement vector using the explicit finest-level
% ownedNodeMask. Replicated interface nodes are compared against their owner.
% No halo/buffer entries should be returned in the local solution vectors.
    assert(mod(globalDOFs,3)==0, 'Expected 3 DOFs per global node.');
    if isnumeric(Uraw) && ~iscell(Uraw)
        assert(isa(Uraw,'double') && isreal(Uraw) && ...
               numel(Uraw)==globalDOFs, ...
            'Global MGPU output must be a real double vector of length %d.', ...
            globalDOFs);
        U = full(Uraw(:));
        maxSharedRelativeMismatch = NaN; % Nothing local to cross-check.
        return;
    end
    assert(iscell(Uraw) && numel(Uraw)==numel(H.partitions), ...
        ['MGPU output must be either a global real double vector or ' ...
         'a cell array of one normal-local DOF vector per GPU.']);
    nGlobalNodes = globalDOFs/3;
    uByNode = zeros(3,nGlobalNodes);
    ownershipCount = zeros(nGlobalNodes,1);
    % First pass: place exactly one value for every global active node.
    for g = 1:numel(H.partitions)
        P = H.partitions{g};
        ids = double(P.globalNodeIds{1}(:));
        local = Uraw{g};
        assert(isa(local,'double') && isreal(local) && ...
               numel(local)==3*numel(ids), ...
            'MGPU output for GPU %d has incorrect type or normal DOF count.',g);
        local = reshape(full(local(:)),3,[]);
        owner = logical(P.ownedNodeMask{1}(:));
        assert(numel(owner)==numel(ids) && ...
               all(ids>=1 & ids<=nGlobalNodes), ...
            'Invalid global IDs or owner mask on GPU %d.',g);
        ownedIds = ids(owner);
        uByNode(:,ownedIds) = local(:,owner);
        ownershipCount(ownedIds) = ownershipCount(ownedIds)+1;
    end
    assert(all(ownershipCount==1), ...
        'The MGPU output cannot be reconstructed: missing/duplicate ownership.');
    % Second pass: test agreement of non-owner (duplicated/shared) nodes.
    discrepancy = 0;
    for g = 1:numel(H.partitions)
        ids = double(H.partitions{g}.globalNodeIds{1}(:));
        local = reshape(full(Uraw{g}(:)),3,[]);
        difference = abs(local - uByNode(:,ids));
        if ~isempty(difference)
            discrepancy = max(discrepancy, max(difference(:)));
        end
    end
    U = reshape(uByNode,[],1);
    maxSharedRelativeMismatch = discrepancy / max(norm(U,inf), eps);
end
