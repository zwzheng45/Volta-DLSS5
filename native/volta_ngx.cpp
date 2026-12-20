// DX12 NGX input for an explicitly configured host. Stage backend/OptiScaler.dll by its
// original name, or backend/volta_ngx_backend.dll for another compatible NGX runtime.
// nvngx_dlss.dll is a feature library, not the NGX runtime.
// Win64 ABI: streamline-sdk-2.14.16/external/ngx-sdk/include/nvsdk_ngx_{defs,params}.h
// and optiscaler/OptiScaler@e7af17ef OptiScaler/inputs/NVNGX_DLSS_Dx12.cpp.
#define VOLTA_UPSCALE_BACKEND L"volta_ngx_backend.dll"
#define VOLTA_NGX_INPUT
#include "upscale_adapters.h"

namespace {
using Result = UINT;
using Progress = void (*)(float, bool*);
constexpr Result success = 1, not_implemented = 0xBAD00012u;
constexpr UINT super_sampling = 1, hdr = 1, low_res_mv = 2, jittered_mv = 4;

// MSVC lays out overloads in reverse declaration order, unlike llvm-mingw. Declare each
// virtual exactly once with a distinct name to match the 17 public NVSDK_NGX_Parameter slots.
struct Params {
    virtual void set_ptr(const char*, void*) = 0;
    virtual void set_resource(const char*, ID3D12Resource*) = 0;
    virtual void set_11(const char*, void*) = 0;
    virtual void set_int(const char*, int) = 0;
    virtual void set_uint(const char*, UINT) = 0;
    virtual void set_double(const char*, double) = 0;
    virtual void set_float(const char*, float) = 0;
    virtual void set_ull(const char*, UINT64) = 0;
    virtual Result get_ptr(const char*, void**) const = 0;
    virtual Result get_resource(const char*, ID3D12Resource**) const = 0;
    virtual Result get_11(const char*, void**) const = 0;
    virtual Result get_int(const char*, int*) const = 0;
    virtual Result get_uint(const char*, UINT*) const = 0;
    virtual Result get_double(const char*, double*) const = 0;
    virtual Result get_float(const char*, float*) const = 0;
    virtual Result get_ull(const char*, UINT64*) const = 0;
    virtual void reset() = 0;

    UINT integer(const char* key, UINT fallback = 0) const {
        UINT u;
        int i;
        if (get_uint(key, &u) == success) return u;
        return get_int(key, &i) == success ? static_cast<UINT>(i) : fallback;
    }
    float number(const char* key, float fallback = 0) const {
        float f;
        return get_float(key, &f) == success ? f : fallback;
    }
    ID3D12Resource* texture(const char* key, bool* untyped = nullptr) const {
        ID3D12Resource* r = nullptr;
        if (get_resource(key, &r) == success && r) return r;
        void* raw = nullptr;
        if (untyped) *untyped = true;
        return get_ptr(key, &raw) == success ? static_cast<ID3D12Resource*>(raw) : nullptr;
    }
};

// NGX parameters do not encode resource states. The host must provide SRV inputs and a UAV
// output. An explicit per-DLL override supports hosts using pixel-only or combined SRVs.
D3D12_RESOURCE_STATES input_state()
{
    wchar_t path[32768];
    DWORD length = GetModuleFileNameW(reinterpret_cast<HMODULE>(&__ImageBase), path, ARRAYSIZE(path));
    if (!length || length >= ARRAYSIZE(path)) return D3D12_RESOURCE_STATE_COMMON;
    auto sep = std::wcsrchr(path, L'\\');
    constexpr wchar_t ini[] = L"\\volta_ngx.ini";
    if (!sep || size_t(sep - path) + ARRAYSIZE(ini) > ARRAYSIZE(path)) return D3D12_RESOURCE_STATE_COMMON;
    std::wmemcpy(sep, ini, ARRAYSIZE(ini));
    const auto state = GetPrivateProfileIntW(L"DX12", L"InputState", D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, path);
    if (state == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE || state == D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE ||
        state == D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE) return static_cast<D3D12_RESOURCE_STATES>(state);
    return D3D12_RESOURCE_STATE_COMMON;  // unknown means pass through untouched
}

bool describe(const void* handle, Params& p, UpscaleFrame& f, bool& untyped)
{
    static const auto state = input_state();
    if (state == D3D12_RESOURCE_STATE_COMMON) return false;
    adapter::Context ctx;
    {
        std::lock_guard guard(adapter::lock);
        const auto it = adapter::contexts.find(handle);
        if (it == adapter::contexts.end()) return false;
        ctx = it->second;
    }
    // Keep virtual calls outside the tracking lock. The incoming parameters belong to the host.
    f.context = reinterpret_cast<uintptr_t>(handle);
    f.route = NR_DLSS;
    f.backend = NR_AUTO;  // a nested FFX or XeSS adapter can identify the selected backend
    f.color = p.texture("Color", &untyped);
    f.color_state = state;
    f.output = p.texture("Output");
    f.width = p.integer("DLSS.Render.Subrect.Dimensions.Width");
    f.height = p.integer("DLSS.Render.Subrect.Dimensions.Height");
    if (!f.width) f.width = ctx.render.x;
    if (!f.height) f.height = ctx.render.y;
    f.color_x = p.integer("DLSS.Input.Color.Subrect.Base.X");
    f.color_y = p.integer("DLSS.Input.Color.Subrect.Base.Y");
    f.output_x = p.integer("DLSS.Output.Subrect.Base.X");
    f.output_y = p.integer("DLSS.Output.Subrect.Base.Y");
    f.hdr = (ctx.flags & hdr) != 0;
    f.pre_exposure = p.number("DLSS.Pre.Exposure", 1);
    f.jitter_x = p.number("Jitter.Offset.X");
    f.jitter_y = p.number("Jitter.Offset.Y");
    f.motion.texture = p.texture("MotionVectors");
    f.motion.x = p.integer("DLSS.Input.MV.Subrect.Base.X");
    f.motion.y = p.integer("DLSS.Input.MV.Subrect.Base.Y");
    f.motion.scale_x = p.number("MV.Scale.X", 1);
    f.motion.scale_y = p.number("MV.Scale.Y", 1);
    f.motion.reset = p.integer("Reset") != 0;
    // NGX does not describe the depth state or clip planes. Leave depth to a nested backend.
    std::lock_guard guard(adapter::lock);
    auto it = adapter::contexts.find(handle);
    if (it == adapter::contexts.end()) return false;
    const bool ready = adapter::prepare(f, it->second, !(ctx.flags & low_res_mv), ctx.flags & jittered_mv);
    f.motion.state = state;
    return ready;
}
} // namespace

VOLTA_API Result NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* list, UINT feature, Params* p, void** handle)
{
    VOLTA_LOOKUP(NVSDK_NGX_D3D12_CreateFeature);
    if (!original) return not_implemented;
    adapter::Context state{};
    if (p && feature == super_sampling) {
        state.display = {p->integer("OutWidth"), p->integer("OutHeight")};
        state.render = {p->integer("Width"), p->integer("Height")};
        state.flags = p->integer("DLSS.Feature.Create.Flags");
    }
    const auto result = original(list, feature, p, handle);
    if (result == success && handle && *handle && p && feature == super_sampling) adapter::remember(*handle, state);
    return result;
}

VOLTA_API Result NVSDK_NGX_D3D12_ReleaseFeature(void* handle)
{
    VOLTA_LOOKUP(NVSDK_NGX_D3D12_ReleaseFeature);
    if (!original) return not_implemented;
    const auto result = original(handle);
    if (result == success) adapter::forget(handle);
    return result;
}

namespace {
using Evaluate = Result (*)(ID3D12GraphicsCommandList*, const void*, Params*, Progress);
Result evaluate(Evaluate original, ID3D12GraphicsCommandList* list, const void* handle, Params* p, Progress progress)
{
    if (!original) return not_implemented;
    UpscaleFrame frame{};
    frame.list = list;
    bool untyped = false;
    UpscaleAdapter adapter;
    auto set_color = [&](ID3D12Resource* color) {
        if (untyped) p->set_ptr("Color", color);
        else p->set_resource("Color", color);
    };
    auto replacement = p && describe(handle, *p, frame, untyped) ? adapter.begin(frame) : nullptr;
    if (replacement) set_color(replacement);
    const auto result = original(list, handle, p, progress);
    if (replacement) set_color(frame.color);
    adapter.end(result == success);
    if (result != success) adapter::invalidate(handle);
    return result;
}
} // namespace

VOLTA_API Result NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* l, const void* h, Params* p, Progress cb)
{
    VOLTA_LOOKUP(NVSDK_NGX_D3D12_EvaluateFeature);
    return evaluate(original, l, h, p, cb);
}
VOLTA_API Result NVSDK_NGX_D3D12_EvaluateFeature_C(ID3D12GraphicsCommandList* l, const void* h, Params* p, Progress cb)
{
    VOLTA_LOOKUP(NVSDK_NGX_D3D12_EvaluateFeature_C);
    if (!original) return NVSDK_NGX_D3D12_EvaluateFeature(l, h, p, cb);
    return evaluate(original, l, h, p, cb);
}

#define FORWARD(name, sig, args) \
    VOLTA_API Result name sig { \
        VOLTA_LOOKUP(name); \
        return original ? original args : not_implemented; \
    }
FORWARD(NVSDK_NGX_D3D12_Init, (UINT64 a, const wchar_t* b, ID3D12Device* c, UINT d), (a,b,c,d))
FORWARD(NVSDK_NGX_D3D12_Init_Ext, (UINT64 a, const wchar_t* b, ID3D12Device* c, UINT d, const void* e), (a,b,c,d,e))
FORWARD(NVSDK_NGX_D3D12_Init_ProjectID,
        (const char* a, UINT b, const char* c, const wchar_t* d, ID3D12Device* e, UINT f, const void* g), (a,b,c,d,e,f,g))
FORWARD(NVSDK_NGX_D3D12_Init_with_ProjectID,
        (const char* a, UINT b, const char* c, const wchar_t* d, ID3D12Device* e, const void* f, UINT g), (a,b,c,d,e,f,g))
FORWARD(NVSDK_NGX_D3D12_GetParameters, (Params** a), (a))
FORWARD(NVSDK_NGX_D3D12_GetCapabilityParameters, (Params** a), (a))
FORWARD(NVSDK_NGX_D3D12_AllocateParameters, (Params** a), (a))
FORWARD(NVSDK_NGX_D3D12_PopulateParameters_Impl, (Params* a), (a))
FORWARD(NVSDK_NGX_D3D12_DestroyParameters, (Params* a), (a))
FORWARD(NVSDK_NGX_D3D12_GetScratchBufferSize, (UINT a, const Params* b, size_t* c), (a,b,c))
FORWARD(NVSDK_NGX_D3D12_GetFeatureRequirements, (void* a, const void* b, void* c), (a,b,c))
FORWARD(NVSDK_NGX_UpdateFeature, (const void* a, UINT b), (a,b))
FORWARD(NVSDK_NGX_D3D12_Shutdown, (), ())
FORWARD(NVSDK_NGX_D3D12_Shutdown1, (ID3D12Device* a), (a))
