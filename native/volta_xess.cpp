// Build as volta_xess.dll. Point the host's XeSSPath at it and put the unmodified XeSS-SR
// runtime at backend/volta_xess_backend.dll. Only D3D12 execution is observed.
// Win64 ABI from https://github.com/intel/xess/tree/de0fb9c1c510661c571164e1418ceca8101dab69/inc/xess
#define VOLTA_UPSCALE_BACKEND L"volta_xess_backend.dll"
#include "upscale_adapters.h"
#include <cstddef>
#ifdef VOLTA_NATIVE_XESS
// The dedicated libxess.dll replacement has a fixed export table, including
// ordinals. Keep the generic host and OptiScaler provider exports unchanged.
#undef VOLTA_API
#define VOLTA_API extern "C"
#endif
#ifdef VOLTA_XESS_PROVIDER
#include <wrl/client.h>
#endif

namespace {
using Handle = void*;
using Result = int;
using adapter::Extent;
using LogCallback = void (*)(const char*, int);
constexpr int no_library = -11, unsupported = -7;
constexpr UINT high_res_mv = 1, inverted = 2, ndc = 16, ldr = 64, jittered = 128;

struct Init {
    Extent output;
    UINT quality, flags, node, visibility;
    ID3D12Heap* temp_buffer;
    UINT64 buffer_offset;
    ID3D12Heap* temp_texture;
    UINT64 texture_offset;
    ID3D12PipelineLibrary* pipeline;
};
struct Execute {
    ID3D12Resource *color, *velocity, *depth, *exposure, *mask, *output;
    float jitter_x, jitter_y, exposure_scale;
    UINT reset, width, height;
    Extent color_base, motion_base, depth_base, mask_base, reserved, output_base;
    ID3D12DescriptorHeap* heap;
    UINT heap_offset;
};
static_assert(sizeof(Init) == 64 && offsetof(Init, flags) == 12);
static_assert(sizeof(Execute) == 136 && offsetof(Execute, color_base) == 72 && offsetof(Execute, heap) == 120);

#ifdef VOLTA_XESS_PROVIDER
// OptiScaler must already be supplying a native-resolution frame. Never change
// its size queries, and never stretch a lower-resolution or dynamic input.
bool native_requested()
{
    static const bool enabled = [] {
        wchar_t path[32768];
        const DWORD n = GetModuleFileNameW(reinterpret_cast<HMODULE>(&__ImageBase), path, ARRAYSIZE(path));
        if (!n || n >= ARRAYSIZE(path)) return false;
        auto* name = std::wcsrchr(path, L'\\');
        constexpr wchar_t ini[] = L"\\volta_output.ini";
        if (!name || size_t(name - path) + ARRAYSIZE(ini) > ARRAYSIZE(path)) return false;
        std::wmemcpy(name, ini, ARRAYSIZE(ini));
        wchar_t value[4]{};
        return GetPrivateProfileStringW(L"Volta", L"Native", L"", value, ARRAYSIZE(value), path) == 1 &&
               value[0] == L'1';
    }();
    return enabled;
}

// The render extent is unused by XeSS (it arrives with each Execute). Keep
// the last successful bypass extent there until XeSS accepts a reset frame.
// Re-init and destroy replace/erase the whole context, including this marker.
bool native_history(Handle context, const UpscaleFrame* completed = nullptr)
{
    std::lock_guard guard(adapter::lock);
    const auto it = adapter::contexts.find(context);
    if (it == adapter::contexts.end()) return false;
    auto& extent = it->second.render;
    const bool previous = extent.x != 0;
    if (completed)
        extent = completed->backend == NR_NATIVE ? Extent{completed->width, completed->height} : Extent{};
    return previous;
}

// Whitelist uncompressed single-plane colour formats. Equal byte sizes are
// insufficient (e.g. packed HDR and RGBA8), and a copy cannot convert colour.
DXGI_FORMAT color_format(DXGI_FORMAT fmt)
{
    switch (fmt) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R11G11B10_FLOAT: return fmt;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

bool can_copy(const UpscaleFrame& f, const Execute& p)
{
    if (f.width != f.out_width || f.height != f.out_height || p.color == p.output ||
        !f.motion.texture || p.output == p.velocity || p.output == p.depth || p.output == p.mask ||
        p.output == p.exposure || f.color_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE ||
        f.output_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) return false;
    const auto type = f.list->GetType();
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE) return false;
    const auto src = p.color->GetDesc(), dst = p.output->GetDesc();
    auto fits = [&](const D3D12_RESOURCE_DESC& d, Extent origin) {
        return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1 &&
               d.SampleDesc.Count == 1 && !(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) &&
               origin.x < d.Width && origin.y < d.Height &&
               f.width <= d.Width - origin.x && f.height <= d.Height - origin.y;
    };
    if (!fits(src, p.color_base) || !fits(dst, p.output_base) ||
        (src.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
        !(dst.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
        color_format(src.Format) == DXGI_FORMAT_UNKNOWN || color_format(src.Format) != color_format(dst.Format))
        return false;
    // A ReShade command list can expose a device wrapper. Compare D3D12
    // adapter identities without holding on to any game objects.
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    if (FAILED(f.list->GetDevice(IID_PPV_ARGS(&device)))) return false;
    const auto id = device->GetAdapterLuid();
    for (auto* image : {p.color, p.output}) {
        Microsoft::WRL::ComPtr<ID3D12Device> owner;
        if (FAILED(image->GetDevice(IID_PPV_ARGS(&owner)))) return false;
        const auto other = owner->GetAdapterLuid();
        if (id.LowPart != other.LowPart || id.HighPart != other.HighPart) return false;
    }
    return true;
}

void copy_native(const UpscaleFrame& f, const Execute& p)
{
    // XeSS declares NON_PIXEL_SHADER_RESOURCE inputs and a UAV output. Touch
    // only mip 0, array slice 0. Responsive mask, exposure and MV stay intact.
    D3D12_RESOURCE_BARRIER barriers[2]{};
    barriers[0].Type = barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barriers[0].Transition = {p.color, 0, f.color_state, D3D12_RESOURCE_STATE_COPY_SOURCE};
    barriers[1].Transition = {p.output, 0, f.output_state, D3D12_RESOURCE_STATE_COPY_DEST};
    f.list->ResourceBarrier(2, barriers);
    D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
    src.Type = dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.pResource = p.color;
    dst.pResource = p.output;
    const D3D12_BOX box{f.color_x, f.color_y, 0, f.color_x + f.width, f.color_y + f.height, 1};
    f.list->CopyTextureRegion(&dst, f.output_x, f.output_y, 0, &src, &box);
    for (auto& b : barriers) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    f.list->ResourceBarrier(2, barriers);
}
#endif

bool describe(Handle context, const Execute& p, UpscaleFrame& f)
{
    std::unique_lock guard(adapter::lock);
    auto it = adapter::contexts.find(context);
    if (it == adapter::contexts.end()) return false;
    auto& ctx = it->second;
    f.context = reinterpret_cast<uintptr_t>(context);
    // When selected by OptiScaler, XeSS is its output. Only an outer adapter
    // can identify the game input. The native build sees the actual game call.
#ifndef VOLTA_XESS_PROVIDER
    f.route = NR_XESS;
#endif
    f.backend = NR_XESS;
    f.color = p.color;
    f.output = p.output;
    f.width = p.width;
    f.height = p.height;
    f.color_x = p.color_base.x;
    f.color_y = p.color_base.y;
    f.output_x = p.output_base.x;
    f.output_y = p.output_base.y;
    f.hdr = !(ctx.flags & ldr);
    f.jitter_x = p.jitter_x * ctx.jitter.x;
    f.jitter_y = p.jitter_y * ctx.jitter.y;
    f.motion.texture = p.velocity;
    f.motion.x = p.motion_base.x;
    f.motion.y = p.motion_base.y;
    f.motion.scale_x = ctx.velocity.x;
    f.motion.scale_y = ctx.velocity.y;
    f.motion.reset = p.reset != 0;
    // XeSS specifies compute-read inputs. It has no clip-plane distances, so use a zero
    // far-plane correction and omit depth if the view doesn't start at the texture origin.
    if (p.depth && !p.depth_base.x && !p.depth_base.y) {
        f.motion.depth = p.depth;
        f.motion.depth_width = p.width;
        f.motion.depth_height = p.height;
        f.motion.depth_inverted = (ctx.flags & inverted) != 0;
    }
    const bool ready = adapter::prepare(f, ctx, ctx.flags & high_res_mv, ctx.flags & jittered, ctx.flags & ndc);
#ifdef VOLTA_XESS_PROVIDER
    // Optional XeSS inputs are left untouched. If required ones are missing,
    // let the real runtime diagnose the invalid call.
    constexpr UINT exposure_texture = 4, responsive_mask = 8;
    const UINT flags = ctx.flags;
    guard.unlock(); // Calls through a D3D12 wrapper must not hold the adapter mutex.
    if (ready && native_requested() && (p.depth || (flags & high_res_mv)) &&
        (p.mask || !(flags & responsive_mask)) && (p.exposure || !(flags & exposure_texture)) &&
        can_copy(f, p))
        f.backend = NR_NATIVE;
#endif
    return ready;
}
} // namespace

VOLTA_API Result xessD3D12Init(Handle context, const Init* p)
{
    VOLTA_LOOKUP(xessD3D12Init);
    if (!original) return no_library;
#ifdef VOLTA_XESS_PROVIDER
    native_requested(); // Read once, outside DllMain and the context lock.
#endif
    const auto result = original(context, p);
    if (!result && p) {
        adapter::Context state{};
        state.display = p->output;
        state.flags = p->flags;
        // Query the actual scales after init, including values set before a reinitialization.
        using GetScale = Result (*)(Handle, float*, float*);
        auto query = [&](const char* name, adapter::Scale& dest) {
            const auto get = reinterpret_cast<GetScale>(adapter::symbol(name));
            adapter::Scale scale;
            if (get && !get(context, &scale.x, &scale.y)) dest = scale;
        };
        query("xessGetJitterScale", state.jitter);
        query("xessGetVelocityScale", state.velocity);
        adapter::remember(context, state);
    }
    return result;
}

VOLTA_API Result xessDestroyContext(Handle context)
{
    VOLTA_LOOKUP(xessDestroyContext);
    if (!original) return no_library;
    const auto result = original(context);
    if (!result) adapter::forget(context);
    return result;
}

VOLTA_API Result xessD3D12Execute(Handle context, ID3D12GraphicsCommandList* list, const Execute* p)
{
    VOLTA_LOOKUP(xessD3D12Execute);
    if (!original) return no_library;
    UpscaleFrame frame{};
    frame.list = list;
    UpscaleAdapter adapter;
    Execute copy;
    const bool ready = p && describe(context, *p, frame);
#ifdef VOLTA_XESS_PROVIDER
    const bool previous = native_requested() && native_history(context);
    if (previous != (frame.backend == NR_NATIVE)) {
        frame.motion.reset = true;
        frame.motion.bias_x = frame.motion.bias_y = 0;
    }
    if (previous && p && frame.backend != NR_NATIVE) {
        copy = *p;
        copy.reset = 1;
        p = &copy;
    }
#endif
    if (ready) {
        if (auto color = adapter.begin(frame)) {
            copy = *p;
            copy.color = color;
#ifdef VOLTA_XESS_PROVIDER
            // Only use a replacement that also satisfies the copy contract.
            // On failure unwind the pre pass before returning to real XeSS.
            if (frame.backend == NR_NATIVE && !can_copy(frame, copy)) {
                adapter.end(false);
                frame.backend = NR_XESS;
                copy = *p;
                copy.reset = 1;
                adapter::invalidate(context);
            }
#endif
            p = &copy;
        }
    }
#ifdef VOLTA_XESS_PROVIDER
    if (frame.backend == NR_NATIVE) {
        copy_native(frame, *p);
        adapter.end(true);
        native_history(context, &frame);
        return 0;
    }
#endif
    const auto result = original(context, list, p);
    adapter.end(result == 0);
    if (result) adapter::invalidate(context);
#ifdef VOLTA_XESS_PROVIDER
    else if (previous) native_history(context, &frame);
#endif
    return result;
}

#define SCALE_SETTER(name, member) \
    VOLTA_API Result name(Handle context, float x, float y) { \
        VOLTA_LOOKUP(name); \
        if (!original) return unsupported; \
        const auto result = original(context, x, y); \
        if (!result) { \
            std::lock_guard guard(adapter::lock); \
            if (auto it = adapter::contexts.find(context); it != adapter::contexts.end()) \
                it->second.member = {x, y}; \
        } \
        return result; \
    }
SCALE_SETTER(xessSetVelocityScale, velocity)
SCALE_SETTER(xessSetJitterScale, jitter)

// Pointer-only SDK structures are opaque here. Preserve floating-point and integer register
// assignments, return codes and callbacks even for calls unrelated to the DX12 upscaler.
#define FORWARD(name, sig, args) \
    VOLTA_API Result name sig { \
        VOLTA_LOOKUP(name); \
        return original ? original args : (adapter::symbol("xessGetVersion") ? unsupported : no_library); \
    }
FORWARD(xessGetVersion, (void* a), (a))
FORWARD(xessGetIntelXeFXVersion, (Handle a, void* b), (a,b))
FORWARD(xessGetProperties, (Handle a, const Extent* b, void* c), (a,b,c))
FORWARD(xessGetInputResolution, (Handle a, const Extent* b, int c, Extent* d), (a,b,c,d))
FORWARD(xessGetOptimalInputResolution, (Handle a, const Extent* b, int c, Extent* d, Extent* e, Extent* f), (a,b,c,d,e,f))
FORWARD(xessGetJitterScale, (Handle a, float* b, float* c), (a,b,c))
FORWARD(xessGetVelocityScale, (Handle a, float* b, float* c), (a,b,c))
FORWARD(xessSetExposureMultiplier, (Handle a, float b), (a,b))
FORWARD(xessGetExposureMultiplier, (Handle a, float* b), (a,b))
FORWARD(xessSetMaxResponsiveMaskValue, (Handle a, float b), (a,b))
FORWARD(xessGetMaxResponsiveMaskValue, (Handle a, float* b), (a,b))
FORWARD(xessSetLoggingCallback, (Handle a, int b, LogCallback c), (a,b,c))
FORWARD(xessIsOptimalDriver, (Handle a), (a))
FORWARD(xessForceLegacyScaleFactors, (Handle a, bool b), (a,b))
FORWARD(xessGetPipelineBuildStatus, (Handle a), (a))
FORWARD(xessSelectNetworkModel, (Handle a, int b), (a,b))
FORWARD(xessStartDump, (Handle a, const void* b), (a,b))
FORWARD(xessGetProfilingData, (Handle a, void** b), (a,b))
FORWARD(xessD3D12CreateContext, (ID3D12Device* a, Handle* b), (a,b))
FORWARD(xessD3D12BuildPipelines, (Handle a, ID3D12PipelineLibrary* b, bool c, UINT d), (a,b,c,d))
FORWARD(xessD3D12GetInitParams, (Handle a, Init* b), (a,b))
FORWARD(xessD3D12GetResourcesToDump, (Handle a, void** b), (a,b))
FORWARD(xessD3D12GetProfilingData, (Handle a, void** b), (a,b))
FORWARD(xessVKGetRequiredInstanceExtensions, (UINT* a, const char* const** b, UINT* c), (a,b,c))
FORWARD(xessVKGetRequiredDeviceExtensions, (void* a, void* b, UINT* c, const char* const** d), (a,b,c,d))
FORWARD(xessVKGetRequiredDeviceFeatures, (void* a, void* b, void** c), (a,b,c))
FORWARD(xessVKCreateContext, (void* a, void* b, void* c, Handle* d), (a,b,c,d))
FORWARD(xessVKBuildPipelines, (Handle a, void* b, bool c, UINT d), (a,b,c,d))
FORWARD(xessVKInit, (Handle a, const void* b), (a,b))
FORWARD(xessVKGetInitParams, (Handle a, void* b), (a,b))
FORWARD(xessVKExecute, (Handle a, void* b, const void* c), (a,b,c))
FORWARD(xessVKGetResourcesToDump, (Handle a, void** b), (a,b))
#ifndef VOLTA_NATIVE_XESS
// libxess_dx11.dll is a separate Intel binary. Forward these only if the selected backend exports them.
FORWARD(xessD3D11CreateContext, (void* a, Handle* b), (a,b))
FORWARD(xessD3D11Init, (Handle a, const void* b), (a,b))
FORWARD(xessD3D11GetInitParams, (Handle a, void* b), (a,b))
FORWARD(xessD3D11Execute, (Handle a, const void* b), (a,b))
#endif
