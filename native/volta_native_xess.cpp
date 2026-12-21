// Intel XeSS-SR 2.0.2.68 Win64 exports outside the public API in volta_xess.cpp.
// Keep the internal interfaces opaque. Only the public D3D12 path reports NR.
#define VOLTA_UPSCALE_BACKEND L"volta_xess_backend.dll"
#include "upscale_adapters.h"

#if !defined(__x86_64__) || !defined(_WIN64)
#error This XeSS export table is only for Win64 x86-64
#endif

// Use the same lazy, absolute-path loader as the D3D12 entry points. No DLL
// loads under DllMain, and a missing private export never selects another DLL.
extern "C" FARPROC resolve_xess_auxiliary(const char* name)
{
    const auto saved = GetLastError();
    const auto target = adapter::symbol(name);
    SetLastError(target ? saved : ERROR_PROC_NOT_FOUND);
    return target;
}

// A single Win64 tail call preserves the caller's stack arguments, return
// address and return convention without declaring undocumented prototypes.
// Reserve 32 bytes for the resolver's home space and keep RSP 16-byte aligned.
// R10 carries the name, leaving integer and floating argument registers intact.
asm(R"(
    .text
    .seh_proc xess_auxiliary
xess_auxiliary:
    subq $168, %rsp
    .seh_stackalloc 168
    .seh_endprologue
    movq %rcx, 32(%rsp)
    movq %rdx, 40(%rsp)
    movq %r8, 48(%rsp)
    movq %r9, 56(%rsp)
    movaps %xmm0, 64(%rsp)
    movaps %xmm1, 80(%rsp)
    movaps %xmm2, 96(%rsp)
    movaps %xmm3, 112(%rsp)
    movaps %xmm4, 128(%rsp)
    movaps %xmm5, 144(%rsp)
    movq %r10, %rcx
    callq resolve_xess_auxiliary
    movaps 64(%rsp), %xmm0
    movaps 80(%rsp), %xmm1
    movaps 96(%rsp), %xmm2
    movaps 112(%rsp), %xmm3
    movaps 128(%rsp), %xmm4
    movaps 144(%rsp), %xmm5
    movq 32(%rsp), %rcx
    movq 40(%rsp), %rdx
    movq 48(%rsp), %r8
    movq 56(%rsp), %r9
    testq %rax, %rax
    jz .Lmissing
    addq $168, %rsp
    jmpq *%rax
.Lmissing:
    addq $168, %rsp
    retq
    .seh_endproc
)");

#define XESS_AUX(name) asm( \
    ".section .rdata,\"dr\"\n.L" #name ": .asciz \"" #name "\"\n" \
    ".text\n.globl " #name "\n" #name ":\n" \
    "leaq .L" #name "(%rip), %r10\njmp xess_auxiliary\n");

XESS_AUX(INTC_D3D11_XessCreateContext)
XESS_AUX(INTC_D3D11_XessDestroyContext)
XESS_AUX(INTC_D3D11_XessExecute)
XESS_AUX(INTC_D3D11_XessForceLegacyScaleFactors)
XESS_AUX(INTC_D3D11_XessGetExposureMultiplier)
XESS_AUX(INTC_D3D11_XessGetInitParams)
XESS_AUX(INTC_D3D11_XessGetInputResolution)
XESS_AUX(INTC_D3D11_XessGetIntelXeFXVersion)
XESS_AUX(INTC_D3D11_XessGetJitterScale)
XESS_AUX(INTC_D3D11_XessGetOptimalInputResolution)
XESS_AUX(INTC_D3D11_XessGetProfilingData)
XESS_AUX(INTC_D3D11_XessGetVelocityScale)
XESS_AUX(INTC_D3D11_XessGetVersion)
XESS_AUX(INTC_D3D11_XessInit)
XESS_AUX(INTC_D3D11_XessIsOptimalDriver)
XESS_AUX(INTC_D3D11_XessSelectNetworkModel)
XESS_AUX(INTC_D3D11_XessSetExposureMultiplier)
XESS_AUX(INTC_D3D11_XessSetJitterScale)
XESS_AUX(INTC_D3D11_XessSetLoggingCallback)
XESS_AUX(INTC_D3D11_XessSetVelocityScale)
XESS_AUX(INTC_D3D12_GetApplicationInfo)
XESS_AUX(INTC_D3D12_GetGpuCrashDumpBufferInfo)
XESS_AUX(INTC_D3D12_GpuCrashDumpOnCommandListCreate)
XESS_AUX(INTC_D3D12_GpuCrashDumpOnCommandListDestroy)
XESS_AUX(INTC_D3D12_GpuCrashDumpOnDeviceDestroy)
XESS_AUX(INTC_D3D12_RegisterDriverCallbacks)
XESS_AUX(xessAILGetDecision)
XESS_AUX(xessAILGetVersion)
XESS_AUX(xessGetContextParameterP)
XESS_AUX(xessSetContextParameterF)
XESS_AUX(xessTrinityCreateContext)
XESS_AUX(xessTrinityGetRequiredDeviceExtensions)
XESS_AUX(xessTrinityGetRequiredDeviceFeatures)
XESS_AUX(xessTrinityGetRequiredInstanceExtensions)
XESS_AUX(xessVKAILGetDecision)
