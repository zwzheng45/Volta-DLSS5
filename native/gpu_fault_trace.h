// Read-only post-removal diagnostics. Does not enable DRED or change device settings.
#pragma once
#ifdef VOLTA_FRAME_TRACE
#ifndef WIDL_EXPLICIT_AGGREGATE_RETURNS
#define WIDL_EXPLICIT_AGGREGATE_RETURNS
#endif
#include <d3d12.h>
#include <wrl/client.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <share.h>
#include <type_traits>

namespace gpu_fault_trace {
namespace detail {

inline FILE* open_log() noexcept
{
    constexpr wchar_t filename[] = L"VoltaGpuFault.log";
    constexpr DWORD capacity = 32768;
    auto* path = static_cast<wchar_t*>(HeapAlloc(GetProcessHeap(), 0, capacity * sizeof(wchar_t)));
    if (!path) return nullptr;
    FILE* log = nullptr;
    DWORD n = GetModuleFileNameW(nullptr, path, capacity);
    if (n && n < capacity) {
        while (n && path[n - 1] != L'\\' && path[n - 1] != L'/') --n;
        if (n && n + ARRAYSIZE(filename) <= capacity) {
            std::memcpy(path + n, filename, sizeof(filename));
            log = _wfsopen(path, L"ab", _SH_DENYNO);
        }
    }
    HeapFree(GetProcessHeap(), 0, path);
    return log;
}

// Bound all strings and keep each record on one UTF-8 line.
struct Name {
    char text[512]{};
    Name(const wchar_t* wide, const char* ansi = nullptr) noexcept
    {
        constexpr int limit = 160;
        int n = 0;
        if (wide && *wide) {
            while (n < limit && wide[n]) ++n;
            WideCharToMultiByte(CP_UTF8, 0, wide, n, text, sizeof(text) - 1, nullptr, nullptr);
        } else if (ansi && *ansi) {
            while (n < limit && ansi[n]) ++n;
            wchar_t tmp[limit];
            const int count = MultiByteToWideChar(CP_ACP, 0, ansi, n, tmp, limit);
            if (count) WideCharToMultiByte(CP_UTF8, 0, tmp, count, text, sizeof(text) - 1, nullptr, nullptr);
        }
        if (!text[0]) text[0] = '-';
        for (char* p = text; *p; ++p) if (static_cast<unsigned char>(*p) < 32 || *p == '"') *p = ' ';
    }
};

inline const char* operation(unsigned op) noexcept
{
    // D3D12_AUTO_BREADCRUMB_OP values in numeric order. Always log the number too.
    static constexpr const char* names[] = {
        "SetMarker", "BeginEvent", "EndEvent", "DrawInstanced", "DrawIndexedInstanced", "ExecuteIndirect",
        "Dispatch", "CopyBufferRegion", "CopyTextureRegion", "CopyResource", "CopyTiles", "ResolveSubresource",
        "ClearRenderTargetView", "ClearUnorderedAccessView", "ClearDepthStencilView", "ResourceBarrier",
        "ExecuteBundle", "Present", "ResolveQueryData", "BeginSubmission", "EndSubmission", "DecodeFrame",
        "ProcessFrames", "AtomicCopyBufferUINT", "AtomicCopyBufferUINT64", "ResolveSubresourceRegion",
        "WriteBufferImmediate", "DecodeFrame1", "SetProtectedResourceSession", "DecodeFrame2", "ProcessFrames1",
        "BuildRaytracingAccelerationStructure", "EmitRaytracingAccelerationStructurePostbuildInfo",
        "CopyRaytracingAccelerationStructure", "DispatchRays", "InitializeMetaCommand", "ExecuteMetaCommand",
        "EstimateMotion", "ResolveMotionVectorHeap", "SetPipelineState1", "InitializeExtensionCommand",
        "ExecuteExtensionCommand", "DispatchMesh", "EncodeFrame", "ResolveEncoderOutputMetadata"
    };
    return op < ARRAYSIZE(names) ? names[op] : "Unknown";
}

template<class Node>
inline void allocations(FILE* log, const char* label, const Node* node) noexcept
{
    unsigned i = 0;
    for (; node && i < 32; node = node->pNext, ++i) {
        // Object pointers are identity hints only. A recently freed object is not callable.
        const void* object = nullptr;
        if constexpr (requires { node->pObject; }) object = node->pObject;
        const auto type = node->AllocationType;
        const char* kind = type == D3D12_DRED_ALLOCATION_TYPE_RESOURCE ? "Resource" :
                           type == D3D12_DRED_ALLOCATION_TYPE_HEAP ? "Heap" :
                           type == D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP ? "DescriptorHeap" : "Object";
        std::fprintf(log, "  %s[%u] %s type=%u object=%p name=\"%s\"\n", label, i, kind, unsigned(type),
                     object, Name(node->ObjectNameW, node->ObjectNameA).text);
    }
    if (!i || node) std::fprintf(log, "  %s %s\n", label, node ? "truncated" : "none");
}

template<class Node>
inline void breadcrumbs(FILE* log, const Node* head) noexcept
{
    // Prefer lists in progress even if the head contains a long tail of queued work.
    unsigned shown = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
        unsigned scanned = 0;
        for (auto* node = head; node; node = node->pNext) {
            if (++scanned > 256) break;
            const UINT total = node->BreadcrumbCount;
            const UINT done = node->pLastBreadcrumbValue ? *node->pLastBreadcrumbValue : 0;
            if ((done > 0 && done < total) != (pass == 0)) continue;
            if (++shown > 24) { std::fputs("  breadcrumbs truncated\n", log); return; }
            std::fprintf(log, "  list=%p \"%s\" queue=%p \"%s\" completed=%s%u/%u\n",
                         static_cast<void*>(node->pCommandList),
                         Name(node->pCommandListDebugNameW, node->pCommandListDebugNameA).text,
                         static_cast<void*>(node->pCommandQueue),
                         Name(node->pCommandQueueDebugNameW, node->pCommandQueueDebugNameA).text,
                         node->pLastBreadcrumbValue ? "" : "unknown/", done, total);
            if (!node->pLastBreadcrumbValue || !node->pCommandHistory || done > total) continue;
            // done counts completed operations. The 65536-entry history ring can
            // overwrite earlier operations even though the counter keeps growing.
            constexpr UINT ring = 65536;
            const UINT oldest = total > ring ? total - ring : 0;
            const UINT begin = done > 4 ? done - 4 : 0;
            const UINT end = total - done > 4 ? done + 4 : total;
            if (begin < oldest) std::fputs("    earlier history overwritten\n", log);
            for (UINT i = begin < oldest ? oldest : begin; i < end; ++i) {
                const unsigned op = unsigned(node->pCommandHistory[i % ring]);
                std::fprintf(log, "    op[%u] %s(%u)%s\n", i, operation(op), op,
                             i + 1 == done ? " last-completed" : i == done ? " next" : "");
            }
            if constexpr (requires { node->pBreadcrumbContexts; }) {
                if (!node->pBreadcrumbContexts) continue;
                UINT printed = 0;
                for (UINT j = 0; j < node->BreadcrumbContextsCount && j < 4096 && printed < 8; ++j) {
                    const auto& c = node->pBreadcrumbContexts[j];
                    if (c.BreadcrumbIndex < begin || c.BreadcrumbIndex >= end) continue;
                    std::fprintf(log, "    context[%u] \"%s\"\n", c.BreadcrumbIndex, Name(c.pContextString).text);
                    ++printed;
                }
            }
        }
    }
    if (!shown) std::fputs("  no outstanding lists\n", log);
}

template<class Interface>
inline void dump(FILE* log, Interface* dred) noexcept
{
    HRESULT fault_hr, crumbs_hr;
    constexpr bool extended = requires { dred->GetPageFaultAllocationOutput1(nullptr); };
    std::conditional_t<extended, D3D12_DRED_PAGE_FAULT_OUTPUT1, D3D12_DRED_PAGE_FAULT_OUTPUT> fault{};
    std::conditional_t<extended, D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1, D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT> crumbs{};
    if constexpr (extended) {
        fault_hr = dred->GetPageFaultAllocationOutput1(&fault);
        crumbs_hr = dred->GetAutoBreadcrumbsOutput1(&crumbs);
    } else {
        fault_hr = dred->GetPageFaultAllocationOutput(&fault);
        crumbs_hr = dred->GetAutoBreadcrumbsOutput(&crumbs);
    }
    std::fprintf(log, "DRED interface=%u page_fault_hr=0x%08x PageFaultVA=0x%016llx\n",
                 unsigned(extended), unsigned(fault_hr), static_cast<unsigned long long>(fault.PageFaultVA));
    if (SUCCEEDED(fault_hr)) {
        allocations(log, "recently-freed", fault.pHeadRecentFreedAllocationNode);
        allocations(log, "existing", fault.pHeadExistingAllocationNode);
    }
    std::fflush(log);
    std::fprintf(log, "breadcrumbs_hr=0x%08x\n", unsigned(crumbs_hr));
    if (SUCCEEDED(crumbs_hr)) breadcrumbs(log, crumbs.pHeadAutoBreadcrumbNode);
}

} // namespace detail

inline void removed(ID3D12Device* device) noexcept
{
    if (!device) return;
    const HRESULT reason = device->GetDeviceRemovedReason();
    if (SUCCEEDED(reason)) return;

    // The watchdog and the render thread can notice the same failure. Never wait
    // on the other notifier and never retain the failed device for diagnostics.
    static std::atomic_flag busy = ATOMIC_FLAG_INIT;
    if (busy.test_and_set(std::memory_order_acquire)) return;
    static ID3D12Device* reported = nullptr;
    if (device != reported) {
        if (FILE* log = detail::open_log()) {
            reported = device;
            SYSTEMTIME now{};
            GetSystemTime(&now);
            const auto luid = device->GetAdapterLuid();
            std::fprintf(log, "\n%04u-%02u-%02uT%02u:%02u:%02u.%03uZ pid=%lu tid=%lu device=%p "
                         "luid=%08x:%08x removed_reason=0x%08x\n",
                         now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond, now.wMilliseconds,
                         GetCurrentProcessId(), GetCurrentThreadId(), static_cast<void*>(device),
                         unsigned(luid.HighPart), unsigned(luid.LowPart), unsigned(reason));
            std::fflush(log);
            Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData1> extended;
            Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData> base;
            HRESULT hr = device->QueryInterface(IID_PPV_ARGS(&extended));
            if (SUCCEEDED(hr)) detail::dump(log, extended.Get());
            else if (SUCCEEDED(hr = device->QueryInterface(IID_PPV_ARGS(&base)))) detail::dump(log, base.Get());
            else std::fprintf(log, "DRED unavailable hr=0x%08x\n", unsigned(hr));
            std::fclose(log);
        }
    }
    busy.clear(std::memory_order_release);
}

} // namespace gpu_fault_trace
#endif // VOLTA_FRAME_TRACE
