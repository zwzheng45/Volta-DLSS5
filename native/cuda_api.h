// Minimal CUDA driver API surface, bound at run time from nvcuda.dll (no CUDA SDK or import library needed).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef struct CUgraph_st* CUgraph;
typedef struct CUgraphExec_st* CUgraphExec;
typedef struct CUextMemory_st* CUexternalMemory;
typedef struct CUextSemaphore_st* CUexternalSemaphore;
typedef unsigned long long CUdeviceptr;

// External memory and semaphores (cuda.h, v1 layouts): D3D12 committed resources and fences shared with CUDA.
enum {
    CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP = 4,
    CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE = 5,
    CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE = 4,
    CUDA_EXTERNAL_MEMORY_DEDICATED = 1,
};

struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
    int type;
    union {
        int fd;
        struct {
            void* handle;
            const void* name;
        } win32;
        const void* nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC {
    int type;
    union {
        int fd;
        struct {
            void* handle;
            const void* name;
        } win32;
        const void* nvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void* fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS {
    struct {
        struct {
            unsigned long long value;
        } fence;
        union {
            void* fence;
            unsigned long long reserved;
        } nvSciSync;
        struct {
            unsigned long long key;
            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

enum {
    CU_CTX_SCHED_AUTO = 0x00,
    CU_CTX_SCHED_SPIN = 0x01,
    CU_CTX_SCHED_YIELD = 0x02,
    CU_CTX_SCHED_BLOCKING_SYNC = 0x04,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
};

#define VD_CUDA_FUNCTIONS(X)                                                                              \
    X(cuInit, CUresult, (unsigned flags))                                                                \
    X(cuDeviceGetCount, CUresult, (int* count))                                                          \
    X(cuDeviceGet, CUresult, (CUdevice* device, int ordinal))                                            \
    X(cuDeviceGetName, CUresult, (char* name, int len, CUdevice dev))                                    \
    X(cuDeviceTotalMem_v2, CUresult, (size_t* bytes, CUdevice dev))                                      \
    X(cuDeviceGetAttribute, CUresult, (int* value, int attribute, CUdevice dev))                         \
    X(cuDeviceGetLuid, CUresult, (char* luid, unsigned* node_mask, CUdevice dev))                        \
    X(cuCtxCreate_v2, CUresult, (CUcontext* ctx, unsigned flags, CUdevice dev))                          \
    X(cuCtxDestroy_v2, CUresult, (CUcontext ctx))                                                        \
    X(cuCtxPushCurrent_v2, CUresult, (CUcontext ctx))                                                    \
    X(cuCtxPopCurrent_v2, CUresult, (CUcontext* ctx))                                                    \
    X(cuCtxSynchronize, CUresult, ())                                                                    \
    X(cuModuleLoadData, CUresult, (CUmodule* module, const void* image))                                 \
    X(cuModuleUnload, CUresult, (CUmodule module))                                                       \
    X(cuModuleGetFunction, CUresult, (CUfunction* fn, CUmodule module, const char* name))                \
    X(cuMemAlloc_v2, CUresult, (CUdeviceptr* ptr, size_t bytes))                                         \
    X(cuMemFree_v2, CUresult, (CUdeviceptr ptr))                                                         \
    X(cuMemsetD8_v2, CUresult, (CUdeviceptr dst, unsigned char value, size_t count))                     \
    X(cuMemcpyHtoD_v2, CUresult, (CUdeviceptr dst, const void* src, size_t bytes))                       \
    X(cuMemcpyDtoH_v2, CUresult, (void* dst, CUdeviceptr src, size_t bytes))                             \
    X(cuMemcpyHtoDAsync_v2, CUresult, (CUdeviceptr dst, const void* src, size_t bytes, CUstream stream)) \
    X(cuMemcpyDtoHAsync_v2, CUresult, (void* dst, CUdeviceptr src, size_t bytes, CUstream stream))       \
    X(cuMemcpyDtoDAsync_v2, CUresult, (CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream))  \
    X(cuMemAllocHost_v2, CUresult, (void** ptr, size_t bytes))                                           \
    X(cuMemFreeHost, CUresult, (void* ptr))                                                              \
    X(cuStreamCreate, CUresult, (CUstream* stream, unsigned flags))                                      \
    X(cuStreamDestroy_v2, CUresult, (CUstream stream))                                                   \
    X(cuStreamSynchronize, CUresult, (CUstream stream))                                                  \
    X(cuStreamQuery, CUresult, (CUstream stream))                                                        \
    X(cuStreamBeginCapture_v2, CUresult, (CUstream stream, int mode))                                    \
    X(cuStreamEndCapture, CUresult, (CUstream stream, CUgraph* graph))                                   \
    X(cuGraphInstantiateWithFlags, CUresult, (CUgraphExec* exec, CUgraph graph, unsigned long long flags)) \
    X(cuGraphUpload, CUresult, (CUgraphExec exec, CUstream stream))                                      \
    X(cuGraphLaunch, CUresult, (CUgraphExec exec, CUstream stream))                                      \
    X(cuGraphDestroy, CUresult, (CUgraph graph))                                                         \
    X(cuGraphExecDestroy, CUresult, (CUgraphExec exec))                                                  \
    X(cuEventCreate, CUresult, (CUevent* event, unsigned flags))                                         \
    X(cuEventRecord, CUresult, (CUevent event, CUstream stream))                                         \
    X(cuEventElapsedTime, CUresult, (float* milliseconds, CUevent start, CUevent end))                   \
    X(cuEventDestroy_v2, CUresult, (CUevent event))                                                      \
    X(cuEventQuery, CUresult, (CUevent event))                                                           \
    X(cuImportExternalMemory, CUresult, (CUexternalMemory* memory, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC* desc)) \
    X(cuExternalMemoryGetMappedBuffer, CUresult, (CUdeviceptr* ptr, CUexternalMemory memory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC* desc)) \
    X(cuDestroyExternalMemory, CUresult, (CUexternalMemory memory))                                      \
    X(cuImportExternalSemaphore, CUresult, (CUexternalSemaphore* semaphore, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC* desc)) \
    X(cuSignalExternalSemaphoresAsync, CUresult, (const CUexternalSemaphore* semaphores, const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS* params, \
                                                  unsigned count, CUstream stream))                      \
    X(cuWaitExternalSemaphoresAsync, CUresult, (const CUexternalSemaphore* semaphores, const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS* params, \
                                                unsigned count, CUstream stream))                        \
    X(cuDestroyExternalSemaphore, CUresult, (CUexternalSemaphore semaphore))                             \
    X(cuLaunchKernel, CUresult, (CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, \
                                 unsigned shared, CUstream stream, void** params, void** extra))         \
    X(cuGetErrorName, CUresult, (CUresult error, const char** text))

struct CudaApi {
#define X(name, ret, args) ret (*name) args = nullptr;
    VD_CUDA_FUNCTIONS(X)
#undef X
    void* library = nullptr;
};

// Loads nvcuda.dll and binds every function; returns false with a message when the driver is missing.
bool cuda_load(CudaApi& api, std::string& error);
