// Test fixture only. Checks forwarding and supplies a successful dispatch without running an upscaler.
#include "ffx_upscale_abi.h"

static int cookie;
extern "C" __declspec(dllexport) ffxReturnCode_t ffxCreateContext(ffxContext* c, ffxCreateContextDescHeader* desc, const ffxAllocationCallbacks*)
{
    if (!c || !desc || desc->type != FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE) return 1;
    *c = &cookie;
    return 0;
}
extern "C" __declspec(dllexport) ffxReturnCode_t ffxDestroyContext(ffxContext* c, const ffxAllocationCallbacks*)
{
    if (!c || *c != &cookie) return 1;
    *c = nullptr;
    return 0;
}
extern "C" __declspec(dllexport) ffxReturnCode_t ffxConfigure(ffxContext* c, const ffxConfigureDescHeader*)
{
    return c && *c == &cookie ? 17 : 1;
}
extern "C" __declspec(dllexport) ffxReturnCode_t ffxQuery(ffxContext* c, ffxQueryDescHeader* desc)
{
    if (c || !desc || desc->type != FFX_API_QUERY_DESC_TYPE_GET_VERSIONS) return 1;
    auto& v = *reinterpret_cast<ffxQueryDescGetVersions*>(desc);
    *v.outputCount = 1;
    if (v.versionIds) *v.versionIds = 0x564f4c5441;
    return 0;
}
extern "C" __declspec(dllexport) ffxReturnCode_t ffxDispatch(ffxContext* c, const ffxDispatchDescHeader* desc)
{
    return c && *c == &cookie && desc && desc->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE ? 0 : 1;
}
