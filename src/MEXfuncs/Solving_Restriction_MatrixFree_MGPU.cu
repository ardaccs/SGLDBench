#include "mex.h"
#include "matrix.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <climits>
#include <cstdio>
#include <omp.h>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            mexErrMsgIdAndTxt("kbyu_single_gpu:cuda",                         \
                "CUDA error at %s:%d: %s",                                   \
                __FILE__, __LINE__, cudaGetErrorString(err__));               \
        }                                                                    \
    } while (0)
//TODO:The check fails to freeGPU memory, implement this!
//TODO: Optimization: Calculate inner computation first so that coincide with the communication of the shared nodes. 
//TODO: Optimization: Use NVSHMEM.
// MEX PRINT function that prints to MATLAB, but can hidner performance
#define MEX_PRINT(...)                                                       \
    do {                                                                     \
        mexPrintf(__VA_ARGS__);                                               \
        mexPrintf("\n");                                                     \
        mexEvalString("drawnow;");                                           \
    } while (0)

struct StreamData
{
    cudaStream_t rightStream;
    cudaStream_t LeftStream;
};

// C++ level 0 corresponds to MATLAB meshHierarchy_(1).
struct Level
{
    int nx = 0;
    int ny = 0;
    int nz = 0;

    int numNodes = 0;
    int numElements = 0;
    int numDOFs = 0;

    size_t numGridNodes = 0;

    // MATLAB-owned host data. These pointers are used only during this MEX call.
    const int32_t* h_nodeToElements = nullptr;
    const int32_t* h_eNodMat = nullptr;
    const int32_t* h_nodGridId = nullptr;
    const int32_t* h_nodMapForward = nullptr;
    const double* h_eleModulus = nullptr;
    const double* h_dK = nullptr;

    // Device hierarchy data.
    int32_t* d_nodeToElements = nullptr;
    int32_t* d_eNodMat = nullptr;
    int32_t* d_nodGridId = nullptr;
    int32_t* d_nodMapForward = nullptr;
    double* d_eleModulus = nullptr;
    double* d_dK = nullptr;

};
struct singleGPUData
{
    int deviceId = -1;

    int numNodes = 0;
    int numElements = 0;
    int numSharedNodes = 0;
    int resX = 0;
    int resY = 0;
    int resZ = 0;
    
    std::vector<Level> levels;
    std::vector<int> spanWidths;

    // MATLAB-owned host data.
    // Valid during this MEX call.
    const int32_t* h_nodeToElements = nullptr;
    const int32_t* h_eNodMat = nullptr;
    const int32_t* h_sharedNodesLocal = nullptr;
    const int32_t* h_coarseNodeGridId = nullptr;
    const int32_t* h_fineNodeMapForward = nullptr;

    const double* h_eleModulus = nullptr;
    const double* h_fineResidual = nullptr;
    // Device data.
    int32_t* d_nodeToElements = nullptr;
    int32_t* d_eNodMat = nullptr;
    int32_t* d_sharedNodesLocal = nullptr;
    double* d_eleModulus = nullptr;
};

static void initializeGPUData(const mxArray* hierarchyMx,
                              int fineLevelIndex, int numGPUs,
                              std::vector<singleGPUData>& gpuData)
{
    const int spanWidth = scalarInt(requireField(hierarchyMx, fineLevelIndex + 1, "spanWidth"), "spanWidth");
    if (spanWidth <= 0) throw std::runtime_error("spanWidth must be positive.");

    gpuData.resize(numGPUs);
    for (int g = 0; g < numGPUs; ++g) {
        singleGPUData& G = gpuData[g];
        G.deviceId = g;
        G.levels.resize(2);
        G.spanWidths.push_back(spanWidth);
        for (int k = 0; k < 2; ++k) {
            Level& L = G.levels[k];
            const int hierarchyIndex = fineLevelIndex + k;
            const mxArray* P = getPartition(hierarchyMx, hierarchyIndex, g, numGPUs);
            L.nx = scalarInt(requireField(hierarchyMx, hierarchyIndex, "resX"), "resX");
            L.ny = scalarInt(requireField(hierarchyMx, hierarchyIndex, "resY"), "resY");
            L.nz = scalarInt(requireField(hierarchyMx, hierarchyIndex, "resZ"), "resZ");
            L.numGridNodes = (size_t)(L.nx + 1) * (size_t)(L.ny + 1) * (size_t)(L.nz + 1);
            if (L.numGridNodes > (size_t)INT_MAX) {
                throw std::runtime_error("Grid exceeds 32-bit indexing used by the unchanged kernel.");
            }
            L.numNodes = scalarInt(requireField(P, 0, "numNodes"), "numNodes");
            L.numElements = scalarInt(requireField(P, 0, "numElements"), "numElements");
            L.numDOFs = L.numNodes * 3;
            L.h_globalNodeIds = int32Array(requireField(P, 0, "globalNodeIds"), "globalNodeIds");
            if (mxGetNumberOfElements(requireField(P, 0, "globalNodeIds")) != (size_t)L.numNodes) {
                throw std::runtime_error("Partition globalNodeIds length does not match numNodes.");
            }
            L.h_nodGridId = int32Array(requireField(P, 0, "nodGridId"), "nodGridId");
            if (mxGetNumberOfElements(requireField(P, 0, "nodGridId")) != (size_t)L.numNodes) {
                throw std::runtime_error("Partition nodGridId length does not match numNodes.");
            }
            if (k == 0) {
                L.numBufferNodes = scalarInt(requireField(P, 0, "numBufferNodes"), "numBufferNodes");
                if (L.numBufferNodes < L.numNodes) {
                    throw std::runtime_error("numBufferNodes must include all local nodes.");
                }
                const mxArray* forward = requireField(P, 0, "nodMapForwardWithHalo");
                L.h_nodMapForward = int32Array(forward, "nodMapForwardWithHalo");
                if (mxGetNumberOfElements(forward) != L.numGridNodes) {
                    throw std::runtime_error("nodMapForwardWithHalo must index the entire fine Cartesian grid.");
                }
                readHaloSide(P, "left", L.left, g > 0 ? g - 1 : -1, g);
                readHaloSide(P, "right", L.right, g + 1 < numGPUs ? g + 1 : -1, g);
            }
        }
        Level& fine = G.levels[0];
        Level& coarse = G.levels[1];
        if (fine.nx != coarse.nx * spanWidth ||
            fine.ny != coarse.ny * spanWidth ||
            fine.nz != coarse.nz * spanWidth) {
            throw std::runtime_error("Fine/coarse Cartesian resolutions do not match spanWidth.");
        }
        G.numNodes = fine.numNodes;
        G.numElements = fine.numElements;
        G.resX = fine.nx; G.resY = fine.ny; G.resZ = fine.nz;
        G.h_coarseNodeGridId = coarse.h_nodGridId;
        G.h_fineNodeMapForward = fine.h_nodMapForward;
    }
    // Verify that every sender destination agrees with the neighbor's halo.
    for (int g = 0; g < numGPUs; ++g) {
        Level& L = gpuData[g].levels[0];
        for (HaloSide* S : {&L.left, &L.right}) {
            for (size_t j = 0; j < S->sendLocal.size(); ++j) {
                int32_t local = S->sendLocal[j];
                int32_t dest = S->sendDestLocal[j];
                if (local < 1 || local > L.numNodes) {
                    throw std::runtime_error("sendLocal index outside normal local nodes.");
                }
                if (dest < 1 || dest > gpuData[S->neighborGPU].levels[0].numBufferNodes) {
                    throw std::runtime_error("sendDestLocal index outside neighbor buffer.");
                }
                if (j && dest != S->sendDestLocal[j-1] + 1) {
                    throw std::runtime_error("sendDestLocal must be contiguous in the halo buffer.");
                }
            }
        }
    }

static void initializeGPUs(
    std::vector<singleGPUData>& gpuData,
    const mxArray* KeMx)
{
    // Validate element stiffness matrix
    if (KeMx == nullptr ||
        !mxIsDouble(KeMx) ||
        mxIsComplex(KeMx) ||
        mxIsSparse(KeMx) ||
        mxGetM(KeMx) != 24 ||
        mxGetN(KeMx) != 24)
    {
        mexErrMsgIdAndTxt(
            "mgpu:Ke",
            "Ke must be a full real 24x24 double matrix.");
    }

    const double* h_Ke = mxGetDoubles(KeMx);

    // ========================================================
    // Initialize each GPU
    // ========================================================

---------------------------------

    mexPrintf("\nAll GPU mesh data initialized.\n");
}
static void freeGPUs(
    std::vector<singleGPUData>& gpuData)
{
    for (auto& G : gpuData)
    {
        CUDA_CHECK(cudaSetDevice(G.deviceId));

        if (G.d_nodeToElements)
            CUDA_CHECK(cudaFree(G.d_nodeToElements));

        if (G.d_eNodMat)
            CUDA_CHECK(cudaFree(G.d_eNodMat));

        if (G.d_eleModulus)
            CUDA_CHECK(cudaFree(G.d_eleModulus));

        if (G.d_sharedNodesLocal)
            CUDA_CHECK(cudaFree(G.d_sharedNodesLocal));

        G.d_nodeToElements = nullptr;
        G.d_eNodMat = nullptr;
        G.d_eleModulus = nullptr;
        G.d_sharedNodesLocal = nullptr;
    }
}
static void copyBoundaryToHalo(
    int8 sourceId,
    double* d_sourceLocal,
    int8 targetId,
    double* d_recvLoval,
    int numBoundaryNodes,
    cudaStream_t stream)
{
    if (numBoundaryNodes <= 0)
        return;

    CUDA_CHECK(cudaSetDevice(G.deviceId));

    // Copy boundary data to halo region on the same GPU
    CUDA_CHECK(cudaMemcpyPeerAsync(
        d_recvLoval,
        targetId,
        d_sourceLocal,
        sourceId,
        static_cast<size_t>(numBoundaryNodes) * sizeof(double),
        stream));
}

__global__ void restrictResidualKernel(
    const int* __restrict__ coarseNodeGridId,
    const int* __restrict__ fineNodeMapForward,
    const double* __restrict__ fineResidual,
    double* __restrict__ coarseResidual,
    int numCoarseNodes,
    int coarseNx,
    int coarseNy,
    int coarseNz,
    int fineNx,
    int fineNy,
    int fineNz,
    int spanWidth)
{
    // Gather per active coarse node
    int coarseNode =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (coarseNode >= numCoarseNodes) {
        return;
    }

    int coarseNyNodes = coarseNy + 1;
    int coarseNxNodes = coarseNx + 1;

    int fineNyNodes = fineNy + 1;
    int fineNxNodes = fineNx + 1;
    int fineNzNodes = fineNz + 1;

    int coarseGridId = coarseNodeGridId[coarseNode] - 1;

    int coarseY =
        coarseGridId % coarseNyNodes;

    int coarseX =
        (coarseGridId / coarseNyNodes)
        % coarseNxNodes;

    int coarseZ =
        coarseGridId /
        (coarseNyNodes * coarseNxNodes);

    int fineCenterY = spanWidth * coarseY;
    int fineCenterX = spanWidth * coarseX;
    int fineCenterZ = spanWidth * coarseZ;

    int radius = spanWidth - 1;

    double resultX = 0.0;
    double resultY = 0.0;
    double resultZ = 0.0;

    #pragma unroll
    for (int dz = -radius; dz <= radius; ++dz)
    {
        int fineZ = fineCenterZ + dz;

        if (fineZ < 0 || fineZ >= fineNzNodes)
            continue;

        double wz = 1.0 - double(abs(dz)) / double(spanWidth);
        #pragma unroll
        for (int dx = -radius; dx <= radius; ++dx)
        {
            int fineX = fineCenterX + dx;

            if (fineX < 0 || fineX >= fineNxNodes)
                continue;

            double wx =
                1.0 - double(abs(dx)) / double(spanWidth);
            #pragma unroll
            for (int dy = -radius; dy <= radius; ++dy)
            {
                int fineY = fineCenterY + dy;

                if (fineY < 0 || fineY >= fineNyNodes)
                    continue;

                double wy =
                    1.0 - double(abs(dy)) / double(spanWidth);

                int fineGridId =
                    fineY
                    + fineX * fineNyNodes
                    + fineZ * fineNyNodes * fineNxNodes;

                int activeFineNode = fineNodeMapForward[fineGridId];

                if (activeFineNode == 0)
                    continue;

                int fineNode = activeFineNode - 1;

                double weight = wx * wy * wz;

                int input = 3 * fineNode;

                resultX +=
                    weight * fineResidual[input + 0];

                resultY +=
                    weight * fineResidual[input + 1];

                resultZ +=
                    weight * fineResidual[input + 2];
            }
        }
    }

    int output = 3 * coarseNode;

    coarseResidual[output + 0] = resultX;
    coarseResidual[output + 1] = resultY;
    coarseResidual[output + 2] = resultZ;

}

void mexFunction(
    int nlhs,
    mxArray* plhs[],
    int nrhs,
    const mxArray* prhs[])
{
    /*
     * Inputs:
     *
     *  0: coarseNodeGridId   [numCoarseNodes x 1], int32
     *  1: fineNodeMapForward [fullFineGridNodes x 1], int32
     *  2: fineResidual       [3*numFineNodes x 1], double
     *  3: coarseNx
     *  4: coarseNy
     *  5: coarseNz
     *  6: fineNx
     *  7: fineNy
     *  8: fineNz
     *  9: spanWidth
     *
     * Output:
     *
     *  coarseResidual [3*numCoarseNodes x 1], double
     */

    if (nrhs != 2) {
        mexErrMsgIdAndTxt(
            "restrict_residual_gpu:nrhs",
            "Need 2 inputs.");
    }

    if (nlhs > 1) {
        mexErrMsgIdAndTxt(
            "restrict_residual_gpu:nlhs",
            "Only one output is supported.");
    }

    const mxArray* hierarchyMx = prhs[0];
    const mxArray* numGPUs = prhs[1];

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount < static_cast<int>(numGPUs)) {
        mexErrMsgIdAndTxt(
            "restrict_residual_gpu:devices",
            "Number of available CUDA devices is less than the specified number.");
    }

    std::vector<singleGPUData> gpuData;
    initializeGPUData(hierarchyMx);
    // Get the byte sizes of the input arrays
    // Allocate device memory for the input arrays
    initializeGPUData(gpuData, KeMx);
    initializeGPUs(gpuData);



    // Dont forget-> what if the avaliable GPUs is larger than the number of GPUs specified in the input.

    int8_t plannedHostNumThreads = numGPUs;
    int cpu_cores = omp_get_num_procs();
    printf("CPU logical threads available: %d\n", cpu_cores);
    omp_set_dynamic(0);
    omp_set_num_threads(THREAD_COUNT);

    const int block = 256;
    const int grid = (G.numNodes + block - 1) / block;
    std::vector<StreamData> comm_stream(numGPUs);

    #pragma omp parallel for num_threads(plannedHostNumThreads)
    for (int i = 0; i < numGPUs; i++) {
        cudaSetDevice(i);

        // Receive/send with left neighbor
        if (i > 0) {
            cudaStreamCreateWithPriority(
                &comm_stream[i].leftStream,
                cudaStreamNonBlocking,
                priority
            );
        }

        // Receive/send with right neighbor
        if (i < numGPUs - 1) {
            cudaStreamCreateWithPriority(
                &comm_stream[i].rightStream,
                cudaStreamNonBlocking,
                priority
            );
        }
    }
    #pragma omp parallel for num_threads(plannedHostNumThreads)
    for (size_t i = 0; i < numGPUs; ++i)
    {
        singleGPUData& G = gpuData[i];
        CUDA_CHECK(cudaSetDevice(G.deviceId));

        #pragma omp single
        {
            printf("Active constant threads running: %d\n", omp_get_num_threads());
        }

        restrictResidualKernel<<<grid, block>>>(
            d_coarseNodeGridId,
            d_fineNodeMapForward,
            d_fineResidual,
            d_coarseResidual,
            numCoarseNodes,
            coarseNx,
            coarseNy,
            coarseNz,
            fineNx,
            fineNy,
            fineNz,
            spanWidth);
        
        #pragma omp barrier
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Copy boundary data to halo regions on neighboring GPUs
        if (i < numGPUs - 1 && i > 0) {
            CUDA_CHECK(cudaMemcpyPeerAsync(
                d_right2Buffer, //SendDestLocal
                G.halo.right.neighborId, //SendDestGPU
                d_rightLocal, //SendLocal
                G.deviceId,
                static_cast<size_t>(numBoundaryNodes) * sizeof(double),
                comm_stream[i].rightStream));
            CUDA_CHECK(cudaMemcpyPeerAsync(
                d_left2Buffer, //SendDestLocal
                G.halo.left.neighborId, //SendDestGPU
                d_leftLocal, //SendLocal
                G.deviceId,
                static_cast<size_t>(numBoundaryNodes) * sizeof(double),
                comm_stream[i].leftStream);
        }
        else if (i == 0) {
            CUDA_CHECK(cudaMemcpyPeerAsync(
                d_right2Buffer, //SendDestLocal
                G.halo.right.neighborId, //SendDestGPU
                d_rightLocal, //SendLocal
                G.deviceId,
                static_cast<size_t>(numBoundaryNodes) * sizeof(double),
                comm_stream[i].rightStream));
        }
        else if (i == numGPUs - 1) {
            CUDA_CHECK(cudaMemcpyPeerAsync(
                d_left2Buffer, //SendDestLocal
                G.halo.left.neighborId, //SendDestGPU
                d_leftLocal, //SendLocal
                G.deviceId,
                static_cast<size_t>(numBoundaryNodes) * sizeof(double),
                comm_stream[i].leftStream);
        }


    }
    
    // use a reduction operation to combine the data on the GPUs, and then copy the result back to the host. This would require more complex code, but it would be more efficient for large problems.
}