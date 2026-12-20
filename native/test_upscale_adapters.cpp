// CPU-only fixture for tools/test_upscale_adapters.py. Independent byte offsets for the Win64
// effect descriptors and MSVC NGX parameter slots catch layout errors in the adapters.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "upscale_frame.h"
#include "dlss_output.h"
#include <cmath>
#include <cstring>
#define API extern "C" __declspec(dllexport)
#define CHECK(test) do { if (!(test)) return __LINE__; } while (0)

API int test_output(const wchar_t* root, int next)
{
    if (next >= 0 && !DlssOutput::save(root, next)) return -2;
    return DlssOutput::selected(root);
}

namespace {
constexpr uintptr_t color = 101, replaced = 102, output = 103, velocity = 104, depth = 105;
struct Test {
    int calls = 0, begins = 0, ends = 0, error = 0, status = -1;
    uintptr_t seen = 0;
    bool replace = true;
    UpscaleFrame frame{};
};
using Bytes = unsigned char;
template<class T> void put(Bytes* p, size_t offset, T value) { std::memcpy(p + offset, &value, sizeof(T)); }
template<class T> T get(const Bytes* p, size_t offset) { T value; std::memcpy(&value, p + offset, sizeof(T)); return value; }
int record(Test* t, uintptr_t input) {
    ++t->calls;
    t->seen = input;
    return t->error;
}
bool close(float a, float b) { return std::fabs(a - b) < 1e-7f; }
bool valid(const Test& t, int n, int route, uintptr_t input, bool reset = true)
{
    const auto& f = t.frame;
    return t.begins == n && t.ends == n && t.calls == n && t.seen == input && t.status == !t.error &&
           f.bytes == sizeof(f) && f.route == route && f.backend == (route == NR_DLSS ? NR_AUTO : route) &&
           f.context == uintptr_t(&t) && f.width == 320 && f.height == 180 && f.out_width == 640 && f.out_height == 360 &&
           uintptr_t(f.color) == color && uintptr_t(f.output) == output && uintptr_t(f.motion.texture) == velocity &&
           f.motion.reset == reset && f.hdr;
}
struct Parameters {
    void** slots;
    Test* context;
    uintptr_t input = color;
};
void set_color(Parameters* p, const char* key, uintptr_t value) {
    if (!std::strcmp(key, "Color")) p->input = value;
}
UINT resource(Parameters* p, const char* key, uintptr_t* value) {
    if (!std::strcmp(key, "Color")) *value = p->input;
    else if (!std::strcmp(key, "Output")) *value = output;
    else if (!std::strcmp(key, "MotionVectors")) *value = velocity;
    else return 0xbad00010;
    return 1;
}
UINT integer(Parameters*, const char* key, UINT* value) {
    if (!std::strcmp(key, "Width")) *value = 400;
    else if (!std::strcmp(key, "Height")) *value = 240;
    else if (!std::strcmp(key, "OutWidth")) *value = 640;
    else if (!std::strcmp(key, "OutHeight")) *value = 360;
    else if (!std::strcmp(key, "DLSS.Render.Subrect.Dimensions.Width")) *value = 320;
    else if (!std::strcmp(key, "DLSS.Render.Subrect.Dimensions.Height")) *value = 180;
    else if (!std::strcmp(key, "DLSS.Feature.Create.Flags")) *value = 3;
    else *value = 0;
    return 1;
}
UINT number(Parameters*, const char* key, float* value) {
    if (!std::strcmp(key, "MV.Scale.X")) *value = -2;
    else if (!std::strcmp(key, "MV.Scale.Y")) *value = 4;
    else if (!std::strcmp(key, "DLSS.Pre.Exposure")) *value = 1.5f;
    else return 0xbad00010;
    return 1;
}
} // namespace

API UINT64 WINAPI VoltaBeginUpscaleD3D12(const UpscaleFrame* f, ID3D12Resource** replacement)
{
    auto& t = *reinterpret_cast<Test*>(f->context);
    ++t.begins;
    t.frame = *f;
    if (t.replace) *replacement = reinterpret_cast<ID3D12Resource*>(replaced);
    return f->context;
}
API void WINAPI VoltaEndUpscaleD3D12(UINT64 token, BOOL status)
{
    auto& t = *reinterpret_cast<Test*>(token);
    ++t.ends;
    t.status = status;
}
API int xessD3D12Init(Test*, const Bytes*) { return 0; }
API int xessDestroyContext(Test*) { return 0; }
API int xessSetVelocityScale(Test*, float x, float y) { return x == -2 && y == 4 ? 0 : -4; }
API int xessGetJitterScale(Test*, float* x, float* y) { *x = 2; *y = 1; return 0; }
API int xessSetExposureMultiplier(Test*, float scale) { return scale == 3.25f ? 67 : -4; }
API int xessD3D12Execute(Test* t, void*, const Bytes* p) { return record(t, get<uintptr_t>(p, 0)); }
API UINT NVSDK_NGX_D3D12_CreateFeature(void*, UINT, Parameters* p, Test** handle) { *handle = p->context; return 1; }
API UINT NVSDK_NGX_D3D12_EvaluateFeature(void*, Test* t, Parameters* p, void*) {
    record(t, p->input);
    return t->error ? 0xbad00005 : 1;
}
API UINT NVSDK_NGX_D3D12_ReleaseFeature(Test*) { return 1; }
API int ffxFsr2ContextCreate(Test*, const UINT*) { return 0; }
API int ffxFsr2ContextDestroy(Test*) { return 0; }
API int ffxFsr2ContextDispatch(Test* t, const Bytes* p) { return record(t, get<uintptr_t>(p, 8)); }
API int ffxFsr3UpscalerContextCreate(Test*, const UINT*) { return 0; }
API int ffxFsr3UpscalerContextDestroy(Test*) { return 0; }
API int ffxFsr3UpscalerContextDispatch(Test* t, const Bytes* p) { return record(t, get<uintptr_t>(p, 8)); }
API int ffxFsr3UpscalerGetSharedResourceDescriptions(Test*, void*) { return 0; }
API float ffxFsr3UpscalerGetUpscaleRatioFromQualityMode(UINT mode) { return 1.5f + mode; }
API float ffxFsr2GetUpscaleRatioFromQualityMode(UINT mode) { return 1.5f + mode; }

#define PROC(name) reinterpret_cast<decltype(&name)>(GetProcAddress(module, #name))
API int test_xess(HMODULE module, BOOL has_addon)
{
    Test t;
    Bytes init[64]{}, p[136]{};
    put(init, 0, 640u); put(init, 4, 360u); put(init, 12, 1u | 2u | 16u | 128u);
    put(p, 0, color); put(p, 8, velocity); put(p, 16, depth); put(p, 40, output);
    put(p, 64, 320u); put(p, 68, 180u);
    auto run = PROC(xessD3D12Execute);
    CHECK(run && PROC(xessD3D12Init)(&t, init) == 0);
    CHECK(PROC(xessSetExposureMultiplier)(&t, 3.25f) == 67);
    CHECK(PROC(xessSetVelocityScale)(&t, -2, 4) == 0);
    CHECK(run(&t, &t, p) == 0 && t.calls == 1 && get<uintptr_t>(p, 0) == color);
    if (!has_addon) {
        CHECK(!t.begins && !t.ends && t.seen == color);
        return PROC(xessDestroyContext)(&t);
    }
    CHECK(valid(t, 1, NR_XESS, replaced));
    auto& m = t.frame.motion;
    CHECK(m.width == 640 && m.height == 360 && m.scale_x == -1 && m.scale_y == -2);
    CHECK(uintptr_t(m.depth) == depth && m.depth_inverted && m.depth_width == 320);
    put(p, 48, 0.25f); put(p, 88, 3u); // jitter and an unsupported depth view origin
    t.replace = false;
    CHECK(run(&t, &t, p) == 0 && valid(t, 2, NR_XESS, color, false));
    CHECK(!m.depth && close(m.bias_x, 0.5f / 320));
    t.error = -4;
    CHECK(run(&t, &t, p) == -4 && valid(t, 3, NR_XESS, color, false));
    t.error = 0;
    CHECK(run(&t, &t, p) == 0 && valid(t, 4, NR_XESS, color));
    CHECK(PROC(xessDestroyContext)(&t) == 0);
    CHECK(run(&t, &t, p) == 0 && t.calls == 5 && t.begins == 4);
    return 0;
}
API int test_ngx(HMODULE module)
{
    Test t, *handle = nullptr;
    void* slots[17]{};
    slots[1] = reinterpret_cast<void*>(set_color);
    slots[9] = reinterpret_cast<void*>(resource);
    slots[12] = reinterpret_cast<void*>(integer);
    slots[14] = reinterpret_cast<void*>(number);
    Parameters p{slots, &t};
    auto run = PROC(NVSDK_NGX_D3D12_EvaluateFeature);
    CHECK(run && PROC(NVSDK_NGX_D3D12_CreateFeature)(&t, 1, &p, &handle) == 1 && handle == &t);
    CHECK(run(&t, handle, &p, nullptr) == 1 && p.input == color && valid(t, 1, NR_DLSS, replaced));
    CHECK(!t.frame.motion.depth && close(t.frame.motion.scale_x, -2.f / 320) && t.frame.pre_exposure == 1.5f);
    t.error = 1;
    CHECK(run(&t, handle, &p, nullptr) == 0xbad00005 && p.input == color && valid(t, 2, NR_DLSS, replaced, false));
    CHECK(PROC(NVSDK_NGX_D3D12_ReleaseFeature)(handle) == 1);
    t.error = 0;
    CHECK(PROC(NVSDK_NGX_D3D12_CreateFeature)(&t, 9, &p, &handle) == 1);
    CHECK(run(&t, handle, &p, nullptr) == 1 && t.calls == 3 && t.begins == 2 && t.seen == color);
    return 0;
}
API int test_fsr(HMODULE module, BOOL third)
{
    Test t;
    UINT init[5]{9, 320, 180, 640, 360};
    Bytes p[1832]{};
    const int size = third ? 176 : 184, state = third ? 40 : 164;
    const int out = third ? 1592 : 1112, jitter = out + size;
    const UINT compute = third ? 4 : 2;
    put(p, 0, &t); put(p, 8, color); put(p, 8 + size, depth); put(p, 8 + 2*size, velocity); put(p, out, output);
    for (int i = 0; i < 3; ++i) put(p, 8 + state + i*size, compute);
    put(p, out + state, compute >> 1);
    put(p, jitter + 8, 2.f); put(p, jitter + 12, -1.f);
    put(p, jitter + 16, 320u); put(p, jitter + 20, 180u);
    put(p, jitter + 36, 0.75f); put(p, jitter + 44, 10.f); put(p, jitter + 48, 1.f);
    auto create = third ? PROC(ffxFsr3UpscalerContextCreate) : PROC(ffxFsr2ContextCreate);
    auto run = third ? PROC(ffxFsr3UpscalerContextDispatch) : PROC(ffxFsr2ContextDispatch);
    auto destroy = third ? PROC(ffxFsr3UpscalerContextDestroy) : PROC(ffxFsr2ContextDestroy);
    auto ratio = third ? PROC(ffxFsr3UpscalerGetUpscaleRatioFromQualityMode) : PROC(ffxFsr2GetUpscaleRatioFromQualityMode);
    CHECK(create && run && destroy && ratio && ratio(1) == 2.5f && create(&t, init) == 0);
    CHECK(run(&t, p) == 0 && valid(t, 1, NR_FSR, replaced) && get<uintptr_t>(p, 8) == color);
    auto& m = t.frame.motion;
    CHECK(m.depth_inverted && close(m.depth_bias, 1.f / 9) && close(m.scale_y, -1.f / 180));
    CHECK(t.frame.pre_exposure == 0.75f);
    put(p, 8 + state + size, 0u);
    t.error = -2;
    CHECK(run(&t, p) == -2 && valid(t, 2, NR_FSR, replaced, false) && !m.depth);
    put(p, 8 + state, 0u);
    CHECK(run(&t, p) == -2 && t.calls == 3 && t.begins == 2 && t.seen == color);
    CHECK(destroy(&t) == 0);
    return 0;
}
