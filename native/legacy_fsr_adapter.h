// Included by one of the two legacy DX12 effect DLLs. These are explicit SDK interfaces,
// not the newer ffxDispatch API. The application's D3D12 backend callbacks remain in place.
#pragma once
#include "upscale_adapters.h"
#include <cstddef>
#include <cstring>

namespace {
using Result = int;
constexpr Result unavailable = static_cast<Result>(0x80000001u);
constexpr UINT hdr = 1, display_mv = 2, jittered_mv = 4, inverted = 8, infinite_z = 16;

// Only the common prefix is read. The complete, unmodified context descriptor and the
// opaque, application-allocated context are passed directly to the matching SDK.
struct CreatePrefix { UINT flags; adapter::Extent render, display; };
#ifdef VOLTA_FSR303
constexpr UINT compute = 4, uav = 2;
struct Resource {
    ID3D12Resource* texture;
    UINT type, format, width, height, depth, mips, flags, usage, state;
    wchar_t name[64];
};
static_assert(sizeof(Resource) == 176 && offsetof(Resource, state) == 40);
#else
constexpr UINT compute = 2, uav = 1;
struct Resource {
    ID3D12Resource* texture;
    wchar_t name[64];
    UINT type, format, width, height, depth, mips, flags, state;
    bool is_depth;
    UINT64 descriptor;
};
static_assert(sizeof(Resource) == 184 && offsetof(Resource, state) == 164);
#endif

struct Dispatch {
    ID3D12GraphicsCommandList* list;
    Resource color, depth, motion, exposure, reactive, transparency;
#ifdef VOLTA_FSR303
    Resource dilated_depth, dilated_motion, previous_nearest;
#endif
    Resource output;
    float jitter_x, jitter_y, scale_x, scale_y;
    adapter::Extent render;
    bool sharpen;
    float sharpness, delta_time, pre_exposure;
    bool reset;
    float camera_near, camera_far, fov, view_scale;
#ifndef VOLTA_FSR303
    bool auto_reactive;
    Resource opaque;
    float tc_threshold, tc_scale, reactive_scale, reactive_max;
#endif
};
#ifdef VOLTA_FSR303
static_assert(sizeof(Dispatch) == 1832 && offsetof(Dispatch, jitter_x) == 1768);
#else
static_assert(sizeof(Dispatch) == 1560 && offsetof(Dispatch, jitter_x) == 1296);
#endif

bool describe(void* context, const Dispatch& p, UpscaleFrame& f)
{
    std::lock_guard guard(adapter::lock);
    const auto it = adapter::contexts.find(context);
    if (it == adapter::contexts.end()) return false;
    auto& ctx = it->second;
    if (p.color.state != compute || (p.output.state != uav && p.output.state != compute)) {
        ctx.previous = {};
        return false;
    }
    f.route = f.backend = NR_FSR;
    f.context = reinterpret_cast<uintptr_t>(context);
    f.list = p.list;
    f.color = p.color.texture;
    f.output = p.output.texture;
    if (p.output.state == compute) f.output_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    f.width = p.render.x;
    f.height = p.render.y;
    f.hdr = (ctx.flags & hdr) != 0;
    f.pre_exposure = p.pre_exposure;
    f.jitter_x = p.jitter_x;
    f.jitter_y = p.jitter_y;
    f.motion.texture = p.motion.state == compute ? p.motion.texture : nullptr;
    f.motion.scale_x = p.scale_x;
    f.motion.scale_y = p.scale_y;
    f.motion.reset = p.reset;
    const float a = p.camera_near, b = p.camera_far;
    const float n = a < b ? a : b, far_z = a < b ? b : a;
    const bool infinite = (ctx.flags & infinite_z) != 0;
    if (p.depth.state == compute && p.depth.texture && n > 0 && far_z > n &&
        std::isfinite(n) && (infinite || std::isfinite(far_z))) {
        f.motion.depth = p.depth.texture;
        f.motion.depth_width = p.render.x;
        f.motion.depth_height = p.render.y;
        f.motion.depth_inverted = (ctx.flags & inverted) != 0;
        f.motion.depth_bias = infinite ? 0.0f : n / (far_z - n);
    }
    return adapter::prepare(f, ctx, ctx.flags & display_mv, ctx.flags & jittered_mv);
}
} // namespace

// Expand the effect-specific prefix before stringifying the export name.
#define LOOKUP(name) VOLTA_LOOKUP(name)
VOLTA_API Result FSR_EXPORT(ContextCreate)(void* context, const CreatePrefix* p)
{
    LOOKUP(FSR_EXPORT(ContextCreate));
    if (!original) return unavailable;
    const auto result = original(context, p);
    if (!result && p) {
#ifdef VOLTA_FSR303
        // Later releases reuse the name but changed the number of FfxResource entries.
        if (!adapter::symbol("ffxFsr3UpscalerGetSharedResourceDescriptions") ||
            adapter::symbol("ffxFsr3UpscalerGetEffectVersion")) return result;
#endif
        adapter::Context state{};
        state.display = p->display;
        state.flags = p->flags;
        adapter::remember(context, state);
    }
    return result;
}
VOLTA_API Result FSR_EXPORT(ContextDestroy)(void* context)
{
    LOOKUP(FSR_EXPORT(ContextDestroy));
    if (!original) return unavailable;
    const auto result = original(context);
    if (!result) adapter::forget(context);
    return result;
}
VOLTA_API Result FSR_EXPORT(ContextDispatch)(void* context, const Dispatch* p)
{
    LOOKUP(FSR_EXPORT(ContextDispatch));
    if (!original) return unavailable;
    UpscaleAdapter adapter;
    UpscaleFrame frame{};
    Dispatch copy;
    if (p && describe(context, *p, frame)) {
        if (auto color = adapter.begin(frame)) {
            std::memcpy(&copy, p, sizeof(copy));
            copy.color.texture = color;
            p = &copy;
        }
    }
    const auto result = original(context, p);
    adapter.end(result == 0);
    if (result) adapter::invalidate(context);
    return result;
}

#define FORWARD(type, name, sig, args, error) \
    VOLTA_API type name sig { \
        LOOKUP(name); \
        return original ? original args : error; \
    }
FORWARD(Result, FSR_EXPORT(ContextGenerateReactiveMask), (void* a, const void* b), (a,b), unavailable)
FORWARD(float, FSR_EXPORT(GetUpscaleRatioFromQualityMode), (UINT a), (a), 0.0f)
FORWARD(Result, FSR_EXPORT(GetRenderResolutionFromQualityMode), (UINT* a, UINT* b, UINT c, UINT d, UINT e),
        (a,b,c,d,e), unavailable)
FORWARD(int, FSR_EXPORT(GetJitterPhaseCount), (int a, int b), (a,b), 0)
FORWARD(Result, FSR_EXPORT(GetJitterOffset), (float* a, float* b, int c, int d), (a,b,c,d), unavailable)
FORWARD(bool, FSR_EXPORT(ResourceIsNull), (Resource a), (a), a.texture == nullptr)
#ifdef VOLTA_FSR303
FORWARD(Result, ffxFsr3UpscalerGetSharedResourceDescriptions, (void* a, void* b), (a,b), unavailable)
#else
// FSR2 can bundle these DX12 helpers into its effect library. Preserve their full Win64 ABI.
FORWARD(size_t, ffxFsr2GetScratchMemorySizeDX12, (), (), 0)
FORWARD(Result, ffxFsr2GetInterfaceDX12, (void* a, ID3D12Device* b, void* c, size_t d), (a,b,c,d), unavailable)
FORWARD(void*, ffxGetDeviceDX12, (ID3D12Device* a), (a), nullptr)
FORWARD(void*, ffxGetCommandListDX12, (ID3D12CommandList* a), (a), nullptr)
FORWARD(Resource, ffxGetResourceDX12, (void* a, ID3D12Resource* b, const wchar_t* c, UINT d, UINT e),
        (a,b,c,d,e), Resource{})
FORWARD(ID3D12Resource*, ffxGetDX12ResourcePtr, (void* a, UINT b), (a,b), nullptr)
#endif
