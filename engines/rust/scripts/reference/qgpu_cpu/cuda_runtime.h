// CPU-only stand-in for <cuda_runtime.h> used to build QGPU's CPU path
// (CpuHandler) without CUDA (rustFEP reference tooling; not part of Q).
// QGPU allocates some device buffers even on its CPU path (they stay
// unused there); here "device" memory is host memory, so allocation,
// clearing, copies and frees behave as on a CUDA machine. Kernel launches
// and the GPU handler are not built at all.
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorNoDevice = 100 };
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

inline cudaError_t qgpu_cpu_no_device(const char* what) {
    std::fprintf(stderr, "qgpu-cpu: CUDA call %s reached in a CPU-only build\n", what);
    std::abort();
    return cudaErrorNoDevice;
}
inline const char* cudaGetErrorString(cudaError_t) { return "no CUDA device (CPU-only build)"; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : qgpu_cpu_no_device("cudaMalloc (out of memory)");
}
template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* d, int v, size_t n) {
    std::memset(d, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
