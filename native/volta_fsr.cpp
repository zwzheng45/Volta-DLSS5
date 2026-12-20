// Optional OptiScaler custom FFX provider. Install as the only DLL in custom/VoltaFSR/ffx/.
// The ordinary FSR upscaler lives one level below it in backend/. All calls go to that
// upscaler, including queries before context creation and calls made without ReShade.
// https://github.com/optiscaler/OptiScaler/blob/master/OptiScaler/misc/CustomProviders.h
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>

#include <cmath>
#include <cwchar>
#include <map>
#include <mutex>
#include <new>

#include "ffx_upscale_abi.h"
#include "upscale_frame.h"

extern "C" IMAGE_DOS_HEADER __ImageBase;

namespace {

using SubmitMotion = void(WINAPI*)(ID3D12GraphicsCommandList*, ID3D12Resource*, UINT, UINT, UINT, float, float, float, float, BOOL);
using SubmitMotionDepth = void(WINAPI*)(ID3D12GraphicsCommandList*, ID3D12Resource*, UINT, UINT, UINT, float, float, float, float, BOOL,
                                        ID3D12Resource*, UINT, UINT, float, BOOL);

struct Backend {
    PfnFfxCreateContext create;
    PfnFfxDestroyContext destroy;
    PfnFfxConfigure configure;
    PfnFfxQuery query;
    PfnFfxDispatch dispatch;
};

Backend load_backend()
{
    // Use the provider's own directory even when OptiScaler and the game have different base paths.
    wchar_t path[32768];
    const DWORD length = GetModuleFileNameW(reinterpret_cast<HMODULE>(&__ImageBase), path, ARRAYSIZE(path));
    if (!length || length >= ARRAYSIZE(path)) return {};
    wchar_t* sep = std::wcsrchr(path, L'\\');
    constexpr wchar_t relative[] = L"\\backend\\volta_fsr_backend.dll";
    if (!sep || size_t(sep - path) + ARRAYSIZE(relative) > ARRAYSIZE(path)) return {};
    std::wmemcpy(sep, relative, ARRAYSIZE(relative));
    HMODULE dll = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) {
        OutputDebugStringW(L"VoltaFSR: cannot load backend\\volta_fsr_backend.dll\n");
        return {};
    }
    Backend api{
        reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(dll, "ffxCreateContext")),
        reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(dll, "ffxDestroyContext")),
        reinterpret_cast<PfnFfxConfigure>(GetProcAddress(dll, "ffxConfigure")),
        reinterpret_cast<PfnFfxQuery>(GetProcAddress(dll, "ffxQuery")),
        reinterpret_cast<PfnFfxDispatch>(GetProcAddress(dll, "ffxDispatch")),
    };
    if (!api.create || !api.destroy || !api.configure || !api.query || !api.dispatch) {
        OutputDebugStringW(L"VoltaFSR: incomplete FFX upscaler exports\n");
        FreeLibrary(dll);
        return {};
    }
    // The backend owns the returned contexts and version strings for the life of the process.
    return api;
}

const Backend& backend()
{
    static const Backend instance = load_backend();
    return instance;
}

struct Upscaler {
    uint32_t flags;
    FfxApiDimensions2D max_size;
    FfxApiDimensions2D previous_size{};
    FfxApiFloatCoords2D previous_jitter{};
};

std::mutex contexts_mutex;
std::map<ffxContext, Upscaler> contexts;

#ifdef VOLTA_NATIVE_FFX
// AMD ffxConfigureDescFrameGeneration, common Win64 prefix in SDK 1.1.0 and FSR SDK 2.4.
// https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.0/ffx-api/include/ffx_api/ffx_framegeneration.h#L88-L97
// https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/framegeneration/include/ffx_framegeneration.h#L98-L107
constexpr uint64_t kConfigureFrameGeneration = 0x00020002u;
struct FrameGenerationPrefix {
    ffxConfigureDescHeader header;
    void* swap_chain;
    void (*present_callback)();
    void* present_context;
    void (*generation_callback)();
    void* generation_context;
    bool enabled;
};
static_assert(offsetof(FrameGenerationPrefix, enabled) == 56 && sizeof(bool) == 1);

void notify_generation(bool enabled)
{
    HMODULE addon = nullptr;
    if (!GetModuleHandleExW(0, L"volta-dlss5.addon64", &addon)) return;
    using Notify = void(WINAPI*)(BOOL);
    if (auto notify = reinterpret_cast<Notify>(GetProcAddress(addon, "VoltaFrameGenerationD3D12")))
        notify(enabled ? TRUE : FALSE);
    FreeLibrary(addon);
}

// The add-on has a single indicator. Retiring one context must not hide another
// active context. A null description denotes a successfully destroyed context.
void track_generation(ffxContext key, const ffxConfigureDescHeader* desc)
{
    static std::mutex mutex;
    static std::map<ffxContext, bool> configured;
    static bool sending = false, pending = false;
    std::unique_lock lock(mutex);
    if (desc) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(desc);
        try {
            configured.insert_or_assign(key, bytes[offsetof(FrameGenerationPrefix, enabled)] != 0);
        } catch (const std::bad_alloc&) {
            return; // Optional telemetry cannot fail a successful game call.
        }
    } else if (!configured.erase(key)) return;

    // Serialise notifications without holding a lock across the add-on or loader.
    pending = true;
    if (sending) return;
    sending = true;
    while (pending) {
        pending = false;
        bool enabled = false;
        for (const auto& entry : configured) enabled |= entry.second;
        lock.unlock();
        notify_generation(enabled);
        lock.lock();
    }
    sending = false;
}
#endif

bool dx12_upscale(const ffxCreateContextDescHeader* desc)
{
    if (!desc || desc->type != FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE) return false;
    for (const auto* next = desc->pNext; next; next = next->pNext) {
        if (next->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12)
            return reinterpret_cast<const ffxCreateBackendDX12Desc*>(next)->device != nullptr;
    }
    return false;
}

struct Motion {
    uint32_t flags{};
    FfxApiDimensions2D output_size{};
    FfxApiDimensions2D size;
    FfxApiFloatCoords2D scale, bias;
    BOOL reset;
    ID3D12Resource* depth = nullptr;
    float depth_bias = 0.0f;
    BOOL depth_inverted = FALSE;
};

// Depth is always at render resolution, even with display-resolution vectors. Missing or unusable
// depth must never prevent motion from reaching the add-on.
void prepare_depth(uint32_t flags, const ffxDispatchDescUpscale& desc, Motion& out)
{
    const auto& depth = desc.depth;
    const auto& tex = depth.description;
    const auto size = desc.renderSize;
    if (!depth.resource || depth.resource == desc.motionVectors.resource || depth.state != FFX_API_RESOURCE_STATE_COMPUTE_READ ||
        tex.type != FFX_API_RESOURCE_TYPE_TEXTURE2D || tex.depth != 1 ||
        (tex.format != FFX_API_SURFACE_FORMAT_R32_FLOAT && tex.format != FFX_API_SURFACE_FORMAT_R32_TYPELESS) ||
        !size.width || !size.height || size.width > tex.width || size.height > tex.height) return;

    // FSR 3 setupDeviceDepthToViewSpaceDepthParams sorts the planes, then applies the flags.
    // OptiScaler can pass the distances swapped for reverse Z. For device depth d, the inverse
    // view depth is proportional to (inverted ? d : 1-d) + n/(f-n), with zero bias at infinity.
    const float a = desc.cameraNear, b = desc.cameraFar;
    if (!(a > 0.0f) || !(b > 0.0f) || a == b) return;
    const float n = a < b ? a : b, f = a < b ? b : a;
    const bool infinite = (flags & FFX_UPSCALE_ENABLE_DEPTH_INFINITE) != 0;
    if (!std::isfinite(n) || (!infinite && !std::isfinite(f))) return;
    out.depth_bias = infinite ? 0.0f : n / (f - n);
    if (!std::isfinite(out.depth_bias)) return;
    out.depth_inverted = (flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) != 0;
    out.depth = static_cast<ID3D12Resource*>(depth.resource);
}

bool prepare_motion(ffxContext context, const ffxDispatchDescUpscale& desc, Motion& out)
{
    std::lock_guard lock(contexts_mutex);
    const auto found = contexts.find(context);
    if (found == contexts.end()) return false;
    auto& up = found->second;
    out.flags = up.flags;
    out.output_size = desc.upscaleSize;
    if (!out.output_size.width && !out.output_size.height) out.output_size = up.max_size;
    const auto previous = up.previous_size;
    up.previous_size = {};  // a skipped frame breaks the history

    const auto& mv = desc.motionVectors;
    const auto& tex = mv.description;
    // OptiScaler submits a compute SRV. The FFX D3D12 backend restores that state on return.
    if (!desc.commandList || !mv.resource || mv.state != FFX_API_RESOURCE_STATE_COMPUTE_READ ||
        tex.type != FFX_API_RESOURCE_TYPE_TEXTURE2D || tex.depth != 1) return false;

    const bool display = (up.flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) != 0;
    const bool jittered = (up.flags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION) != 0;
    auto size = display ? desc.upscaleSize : desc.renderSize;
    if (display && !size.width && !size.height) size = up.max_size;
    if (!size.width || !size.height || size.width > tex.width || size.height > tex.height) return false;
    const auto scale = desc.motionVectorScale;
    const auto jitter = desc.jitterOffset;
    if (!std::isfinite(scale.x) || !std::isfinite(scale.y) || scale.x == 0 || scale.y == 0 ||
        (jittered && (!std::isfinite(jitter.x) || !std::isfinite(jitter.y)))) return false;

    // FSR 3's MotionVectorScale and MotionVectorJitterCancellation use the active image size.
    // Its LoadInputMotionVector subtracts (previous jitter - current jitter) in UV units.
    out.size = size;
    out.scale = {scale.x / size.width, scale.y / size.height};
    out.reset = desc.reset || previous.width != size.width || previous.height != size.height;
    if (jittered && !out.reset) {
        out.bias = {(jitter.x - up.previous_jitter.x) / size.width, (jitter.y - up.previous_jitter.y) / size.height};
        if (!std::isfinite(out.bias.x) || !std::isfinite(out.bias.y)) return false;
    }
    up.previous_size = size;
    up.previous_jitter = jitter;
    prepare_depth(up.flags, desc, out);
    return true;
}

void break_history(ffxContext context)
{
    std::lock_guard lock(contexts_mutex);
    if (const auto found = contexts.find(context); found != contexts.end()) found->second.previous_size = {};
}

void submit_motion(ffxContext context, const ffxDispatchDescUpscale& desc, const Motion& mv)
{
    // ReShade can unload its add-ons. Hold a reference across this call only, outside the context lock.
    HMODULE addon = nullptr;
    if (GetModuleHandleExW(0, L"volta-dlss5.addon64", &addon)) {
        const auto submit_depth = reinterpret_cast<SubmitMotionDepth>(GetProcAddress(addon, "VoltaSubmitMotionDepthD3D12"));
        const auto submit = submit_depth ? nullptr : reinterpret_cast<SubmitMotion>(GetProcAddress(addon, "VoltaSubmitMotionD3D12"));
        auto* list = static_cast<ID3D12GraphicsCommandList*>(desc.commandList);
        auto* source = static_cast<ID3D12Resource*>(desc.motionVectors.resource);
        constexpr UINT state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        if (submit_depth) {
            submit_depth(list, source, state, mv.size.width, mv.size.height, mv.scale.x, mv.scale.y, mv.bias.x, mv.bias.y, mv.reset,
                         mv.depth, desc.renderSize.width, desc.renderSize.height, mv.depth_bias, mv.depth_inverted);
        } else if (submit) {
            submit(list, source, state, mv.size.width, mv.size.height, mv.scale.x, mv.scale.y, mv.bias.x, mv.bias.y, mv.reset);
        }
        FreeLibrary(addon);
        if (submit_depth || submit) return;
    }
    break_history(context);
}

}  // namespace

extern "C" __declspec(dllexport) ffxReturnCode_t ffxCreateContext(ffxContext* context, ffxCreateContextDescHeader* desc,
                                                                 const ffxAllocationCallbacks* alloc)
{
    const auto create = backend().create;
    if (!create) return FFX_API_RETURN_NO_PROVIDER;
    const auto result = create(context, desc, alloc);
    if (result == FFX_API_RETURN_OK && context && *context && dx12_upscale(desc)) {
        const auto& up = *reinterpret_cast<const ffxCreateContextDescUpscale*>(desc);
        try {
            std::lock_guard lock(contexts_mutex);
            contexts.insert_or_assign(*context, Upscaler{up.flags, up.maxUpscaleSize});
        } catch (const std::bad_alloc&) {
            OutputDebugStringW(L"VoltaFSR: cannot track motion for this context\n");
        }
    }
    return result;
}

extern "C" __declspec(dllexport) ffxReturnCode_t ffxDestroyContext(ffxContext* context, const ffxAllocationCallbacks* alloc)
{
    const auto destroy = backend().destroy;
    if (!destroy) return FFX_API_RETURN_NO_PROVIDER;
    const auto key = context ? *context : nullptr;
    const auto result = destroy(context, alloc);
    if (result == FFX_API_RETURN_OK && key) {
#ifdef VOLTA_NATIVE_FFX
        track_generation(key, nullptr);
#endif
        std::lock_guard lock(contexts_mutex);
        contexts.erase(key);
    }
    return result;
}

extern "C" __declspec(dllexport) ffxReturnCode_t ffxConfigure(ffxContext* context, const ffxConfigureDescHeader* desc)
{
    const auto configure = backend().configure;
    if (!configure) return FFX_API_RETURN_NO_PROVIDER;
    const auto result = configure(context, desc);
#ifdef VOLTA_NATIVE_FFX
    if (result == FFX_API_RETURN_OK && context && *context && desc && desc->type == kConfigureFrameGeneration)
        track_generation(*context, desc);
#endif
    return result;
}

extern "C" __declspec(dllexport) ffxReturnCode_t ffxQuery(ffxContext* context, ffxQueryDescHeader* desc)
{
    const auto query = backend().query;
    return query ? query(context, desc) : FFX_API_RETURN_NO_PROVIDER;
}

extern "C" __declspec(dllexport) ffxReturnCode_t ffxDispatch(ffxContext* context, const ffxDispatchDescHeader* desc)
{
    const auto dispatch = backend().dispatch;
    if (!dispatch) return FFX_API_RETURN_NO_PROVIDER;
    if (!context || !*context || !desc || desc->type != FFX_API_DISPATCH_DESC_TYPE_UPSCALE) return dispatch(context, desc);
    const auto& up = *reinterpret_cast<const ffxDispatchDescUpscale*>(desc);
    Motion mv{};
    if (!prepare_motion(*context, up, mv)) return dispatch(context, desc);

    UpscaleFrame frame{};
    // A provider alone can only identify its backend. An outer NGX adapter owns
    // the DLSS input when installed. The native variant sees the game call directly.
#ifdef VOLTA_NATIVE_FFX
    frame.route = NR_FSR;
#endif
    frame.backend = NR_FSR;
    frame.context = reinterpret_cast<uintptr_t>(*context);
    frame.list = static_cast<ID3D12GraphicsCommandList*>(up.commandList);
    if (up.color.state == FFX_API_RESOURCE_STATE_COMPUTE_READ)
        frame.color = static_cast<ID3D12Resource*>(up.color.resource);
    if (up.output.state == 2u) // FFX_API_RESOURCE_STATE_UNORDERED_ACCESS
        frame.output = static_cast<ID3D12Resource*>(up.output.resource);
    frame.width = up.renderSize.width;
    frame.height = up.renderSize.height;
    frame.out_width = mv.output_size.width;
    frame.out_height = mv.output_size.height;
    frame.hdr = (mv.flags & 1u) != 0;
    frame.pre_exposure = up.preExposure;
    frame.jitter_x = up.jitterOffset.x;
    frame.jitter_y = up.jitterOffset.y;
    frame.motion = {static_cast<ID3D12Resource*>(up.motionVectors.resource), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    0, 0, mv.size.width, mv.size.height, mv.scale.x, mv.scale.y, mv.bias.x, mv.bias.y, mv.reset != FALSE,
                    mv.depth, frame.width, frame.height, mv.depth_bias, mv.depth_inverted != FALSE};
    UpscaleAdapter adapter;
    auto* input = adapter.begin(frame);
    auto local = up;
    if (input) local.color.resource = input;
    const auto result = dispatch(context, input ? &local.header : desc);
    const bool connected = adapter.connected();
    adapter.end(result == FFX_API_RETURN_OK);
    if (result != FFX_API_RETURN_OK) break_history(*context);
    else if (!connected) submit_motion(*context, up, mv);
    return result;
}
