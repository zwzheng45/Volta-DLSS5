// Test-only NGX ABI stub. No vendor implementation lives here. EvaluateFeature
// returns control to fakegame12, which records the selected real upscaler.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "test_ngx.h"

namespace {
char token;
bool active = false;
}

extern "C" __declspec(dllexport) UINT NVSDK_NGX_D3D12_CreateFeature(
    ID3D12GraphicsCommandList* list, UINT type, TestNgxParams* params, void** handle)
{
    if (!list || type != 1 || !params || !handle || active) return 0;
    *handle = &token;
    active = true;
    return 1;
}

extern "C" __declspec(dllexport) UINT NVSDK_NGX_D3D12_EvaluateFeature(
    ID3D12GraphicsCommandList* list, const void* handle, TestNgxParams* p, TestNgxProgress)
{
    if (!list || !active || handle != &token || !p || !p->inner || !p->motion || !p->color) return 0;
    if (++p->calls != 1) return 0;
    p->received = p->color;
    return p->inner(list, *p->motion, p->received) ? 1 : 0;
}

extern "C" __declspec(dllexport) UINT NVSDK_NGX_D3D12_ReleaseFeature(void* handle)
{
    if (handle != &token || !active) return 0;
    active = false;
    return 1;
}
