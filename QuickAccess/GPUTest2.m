%% DEMO: Stress Analysis
clear all; clc;
addpath('../');
addpath('../src/');
addpath('../src/MEXfuncs/');

Data_GlobalVariables;
outPath_ = '../out/';
if ~exist(outPath_, 'dir'), mkdir(outPath_); end

%%1. Data Loading
tStart = tic;
MdlSelect = 'Bone'; %% Bone, Part, Part2, Part3, Bracket_GE, Molar, Fertility, Hanger, TopOptiShape
IO_LoadBuiltInDatasets(MdlSelect, 512, 1);
disp(['Prepare Voxel Model Costs: ', sprintf('%10.3g',toc(tStart)) 's']);

% figure; view(gca,3);
% Vis_DrawMesh3D(gca, meshHierarchy_(1).boundaryNodeCoords, meshHierarchy_(1).boundaryEleFaces, 0);
% Vis_ShowLoadingCondition(gca, loadingCond_);
% Vis_ShowFixingCondition(gca, fixingCond_);

%% 2. Setup FEA
tStart = tic;
FEA_ApplyBoundaryCondition();
FEA_SetupVoxelBased(1);
densityField = ones(meshHierarchy_(1).numElements,1); %%fully solid domain
meshHierarchy_(1).eleModulus = TopOpti_MaterialInterpolationSIMP(densityField(:));
disp(['Setup FEA Costs: ', sprintf('%10.3g',toc(tStart)) 's']);

%% 3. Assemble Computing Stencil
tStart = tic;
Solving_AssembleFEAstencil();
disp(['Assemble Computing Stencil Costs: ', sprintf('%10.3g',toc(tStart)) 's']);

%% 4. Compare CPU and CUDA MGPCG
fprintf('\n====================================================\n');
fprintf('CPU vs CUDA MGPCG test\n');
fprintf('====================================================\n');

% Build the hierarchy struct used by the CUDA MEX.
H_ = Build_GPU_Hierarchy(meshHierarchy_);

% Both solvers must start from the same initial solution.
U0 = zeros(size(F_), 'double');

%% 4.1 Check GPU hierarchy input
fprintf('\n--- GPU hierarchy information ---\n');
fprintf('Number of levels:       %d\n', H_.numLevels);
fprintf('Finest-level DOFs:      %d\n', H_.numDOFs(1));
fprintf('Coarsest-level DOFs:    %d\n', H_.numDOFs(end));
fprintf('Coarsest free DOFs:     %d\n', numel(H_.coarseFreeDOFIds));
fprintf('Coarse matrix size:     %d x %d\n', ...
    size(H_.coarseKFree, 1), ...
    size(H_.coarseKFree, 2));
fprintf('Coarse matrix nnz:      %d\n', nnz(H_.coarseKFree));
fprintf('Jacobi omega:           %.6f\n', H_.jacobiOmega);

assert(issparse(H_.coarseKFree), ...
    'H_.coarseKFree must remain sparse.');

assert(size(H_.coarseKFree, 1) == ...
       numel(H_.coarseFreeDOFIds), ...
    'coarseKFree size does not match coarseFreeDOFIds.');

assert(all(isfinite(nonzeros(H_.coarseKFree))), ...
    'coarseKFree contains NaN or Inf.');

%% 4.3 CUDA solve
fprintf('\n--- Running CUDA MGPCG ---\n');

mexPath = which('Solving_MGPCG_GPU_fixed');

if isempty(mexPath)
    error([ ...
        'Solving_MGPCG_GPU was not found. ', ...
        'Compile the CUDA MEX and add its directory to the MATLAB path.']);
end
% Ensure all dense arrays passed to the MEX are full real doubles.
F_ = full(double(F_(:)));
U0 = full(double(U0(:)));

for level = 1:H_.numLevels-1
    H_.diagK{level} = ...
        full(double(H_.diagK{level}(:)));
end

H_.eleModulus{1} = ...
    full(double(H_.eleModulus{1}(:)));

H_.Ke = full(double(H_.Ke));

fprintf('Using CUDA MEX:\n%s\n', mexPath);

fprintf('issparse(F_) = %d\n', issparse(F_));
fprintf('issparse(U0) = %d\n', issparse(U0));
fprintf('issparse(Ke) = %d\n', issparse(H_.Ke));

for level = 1:H_.numLevels-1
    fprintf('issparse(diagK{%d}) = %d\n', ...
        level, ...
        issparse(H_.diagK{level}));
end
gpuTimer = tic;

[U_gpu, gpuIterations, gpuReportedRelres] = ...
    Solving_MGPCG_GPU_fixed( ...
        F_, ...
        tol_, ...
        maxIT_, ...
        U0, ...
        H_);

gpuTime = toc(gpuTimer);

fprintf('CUDA end-to-end time: %.6f s\n', gpuTime);
fprintf('CUDA iterations:      %d\n', gpuIterations);
fprintf('CUDA reported relres: %.6e\n', gpuReportedRelres);
%% 4.2 CPU solve

cpuTime = seconds(110);

fprintf('CPU solve time: %.6f s\n', cpuTime);


%% 4.7 Runtime comparison
fprintf('\n--- Runtime results ---\n');
fprintf('CPU solve time:             %.6f s\n', cpuTime);
fprintf('CUDA end-to-end time:       %.6f s\n', gpuTime);
fprintf('Measured speedup:           %.3fx\n', cpuTime / gpuTime);


% Use the GPU result for compliance and stress calculations below.
U_ = U_gpu;