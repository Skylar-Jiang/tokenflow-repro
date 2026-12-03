#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(cudaError_t status, const char* expression) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", expression, cudaGetErrorString(status));
        std::exit(2);
    }
}
#define CUDA(expression) check((expression), #expression)

constexpr size_t bytes = 16 * 1024 * 1024;
constexpr size_t words = bytes / sizeof(uint4);

__global__ void write_kv(uint4* host, const uint4* device) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += blockDim.x * gridDim.x) {
        host[i] = device[i];
    }
}

__global__ void load_kv(uint4* device, const uint4* host) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += blockDim.x * gridDim.x) {
        device[i] = host[i];
    }
}

__global__ void hold_ready_gate() {
    const auto start = clock64();
    while (clock64() - start < 6'000'000) {
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const bool direct = std::strcmp(argv[1], "direct") == 0;
    const bool both_mapped = std::strcmp(argv[1], "both-mapped") == 0;
    const bool serialized = std::strcmp(argv[2], "serial") == 0;
    CUDA(cudaSetDeviceFlags(cudaDeviceMapHost));
    cudaDeviceProp props{};
    CUDA(cudaGetDeviceProperties(&props, 0));
    std::fprintf(stderr, "%s mapped=%d concurrent_kernels=%d copy_engines=%d\n",
                 props.name, props.canMapHostMemory, props.concurrentKernels, props.asyncEngineCount);

    uint4 *host_load, *host_write, *dev_load, *dev_write, *mapped_load, *mapped_write;
    CUDA(cudaHostAlloc(&host_load, bytes, cudaHostAllocMapped));
    CUDA(cudaHostAlloc(&host_write, bytes, cudaHostAllocMapped));
    CUDA(cudaHostGetDevicePointer(&mapped_load, host_load, 0));
    CUDA(cudaHostGetDevicePointer(&mapped_write, host_write, 0));
    std::fprintf(stderr, "host_alias_same=%d,%d\n", host_load==mapped_load, host_write==mapped_write);
    CUDA(cudaMalloc(&dev_load, bytes));
    CUDA(cudaMalloc(&dev_write, bytes));
    std::memset(host_load, 0x5a, bytes);
    CUDA(cudaMemset(dev_write, 0xa7, bytes));

    cudaStream_t gate, write, load;
    CUDA(cudaStreamCreateWithFlags(&gate, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&write, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&load, cudaStreamNonBlocking));
    cudaEvent_t ready, wb, we, lb, le;
    for (auto* ev : {&ready, &wb, &we, &lb, &le}) CUDA(cudaEventCreate(ev));
    std::puts("repeat,write_start_ms,write_end_ms,load_start_ms,load_end_ms,span_ms,overlap_ms");
    for (int repeat=0; repeat<8; ++repeat) {
        std::memset(host_write, 0, bytes);
        CUDA(cudaMemset(dev_load, 0, bytes));
        CUDA(cudaDeviceSynchronize());
        hold_ready_gate<<<1,1,0,gate>>>();
        CUDA(cudaEventRecord(ready, gate));
        CUDA(cudaStreamWaitEvent(write, ready));
        CUDA(cudaStreamWaitEvent(load, ready));
        CUDA(cudaEventRecord(wb, write));
        if (direct) {
            CUDA(cudaMemcpyAsync(host_write, dev_write, bytes, cudaMemcpyDeviceToHost, write));
        } else {
            write_kv<<<12,256,0,write>>>(mapped_write, dev_write);
        }
        CUDA(cudaEventRecord(we, write));
        if (serialized) CUDA(cudaStreamWaitEvent(load, we));
        CUDA(cudaEventRecord(lb, load));
        if (both_mapped) {
            load_kv<<<12,256,0,load>>>(dev_load, mapped_load);
        } else {
            CUDA(cudaMemcpyAsync(dev_load, host_load, bytes, cudaMemcpyHostToDevice, load));
        }
        CUDA(cudaEventRecord(le, load));
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        float t[4];
        cudaEvent_t e[] = {wb, we, lb, le};
        for (int i=0;i<4;++i) CUDA(cudaEventElapsedTime(&t[i], ready, e[i]));
        std::printf("%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", repeat,t[0],t[1],t[2],t[3],
                    std::max(t[1],t[3])-std::min(t[0],t[2]),
                    std::max(0.f,std::min(t[1],t[3])-std::max(t[0],t[2])));
        const auto* cpu_output = reinterpret_cast<const unsigned char*>(host_write);
        if (std::any_of(cpu_output,cpu_output+bytes,[](auto x){return x!=0xa7;})) return 3;
        CUDA(cudaMemcpy(host_write, dev_load, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(host_write, host_load, bytes)!=0) return 4;
    }
    CUDA(cudaFree(dev_load));
    CUDA(cudaFree(dev_write));
    CUDA(cudaFreeHost(host_load));
    CUDA(cudaFreeHost(host_write));
    return 0;
}
