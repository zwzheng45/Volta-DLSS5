// Windows x64 subset of the public AMD FSR SDK 2.4.0 C ABI. Only the formats that
// this provider reads are defined here. All other descriptors pass through untouched.
// https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX
// api/include/{ffx_api.h,ffx_api_types.h,dx12/ffx_api_dx12.h}, upscalers/include/ffx_upscale.h
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once
#include <cstddef>
#include <cstdint>

struct ID3D12Device;
struct ffxAllocationCallbacks;
using ffxContext = void*;
using ffxReturnCode_t = uint32_t;

constexpr ffxReturnCode_t FFX_API_RETURN_OK = 0;
constexpr ffxReturnCode_t FFX_API_RETURN_NO_PROVIDER = 4;
constexpr uint64_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12 = 2;
constexpr uint64_t FFX_API_QUERY_DESC_TYPE_GET_VERSIONS = 4;
constexpr uint64_t FFX_API_DESC_TYPE_OVERRIDE_VERSION = 5;
constexpr uint64_t FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE = 0x10000;
constexpr uint64_t FFX_API_DISPATCH_DESC_TYPE_UPSCALE = 0x10001;
constexpr uint32_t FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS = 1u << 1;
constexpr uint32_t FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION = 1u << 2;
constexpr uint32_t FFX_UPSCALE_ENABLE_DEPTH_INVERTED = 1u << 3;
constexpr uint32_t FFX_UPSCALE_ENABLE_DEPTH_INFINITE = 1u << 4;
constexpr uint32_t FFX_API_SURFACE_FORMAT_R32_FLOAT = 28;
constexpr uint32_t FFX_API_SURFACE_FORMAT_R32_TYPELESS = 37;
constexpr uint32_t FFX_API_RESOURCE_TYPE_TEXTURE2D = 2;
constexpr uint32_t FFX_API_RESOURCE_STATE_COMPUTE_READ = 1u << 2;

struct ffxApiHeader {
    uint64_t type;
    ffxApiHeader* pNext;
};
using ffxCreateContextDescHeader = ffxApiHeader;
using ffxConfigureDescHeader = ffxApiHeader;
using ffxQueryDescHeader = ffxApiHeader;
using ffxDispatchDescHeader = ffxApiHeader;

struct ffxQueryDescGetVersions {
    ffxQueryDescHeader header;
    uint64_t createDescType;
    void* device;
    uint64_t* outputCount;
    uint64_t* versionIds;
    const char** versionNames;
};
struct ffxOverrideVersion {
    ffxApiHeader header;
    uint64_t versionId;
};

struct FfxApiDimensions2D { uint32_t width, height; };
struct FfxApiFloatCoords2D { float x, y; };
struct FfxApiResourceDescription {
    uint32_t type, format, width, height, depth, mipCount, flags, usage;
};
struct FfxApiResource {
    void* resource;
    FfxApiResourceDescription description;
    uint32_t state;
};

struct ffxCreateBackendDX12Desc {
    ffxCreateContextDescHeader header;
    ID3D12Device* device;
};
struct ffxCreateContextDescUpscale {
    ffxCreateContextDescHeader header;
    uint32_t flags;
    FfxApiDimensions2D maxRenderSize, maxUpscaleSize;
    void (*fpMessage)(uint32_t, const wchar_t*);
};
struct ffxDispatchDescUpscale {
    ffxDispatchDescHeader header;
    void* commandList;
    FfxApiResource color, depth, motionVectors, exposure, reactive, transparencyAndComposition, output;
    FfxApiFloatCoords2D jitterOffset, motionVectorScale;
    FfxApiDimensions2D renderSize, upscaleSize;
    bool enableSharpening;
    float sharpness, frameTimeDelta, preExposure;
    bool reset;
    float cameraNear, cameraFar, cameraFovAngleVertical, viewSpaceToMetersFactor;
    uint32_t flags;
};

static_assert(sizeof(void*) == 8 && sizeof(ffxApiHeader) == 16 && sizeof(FfxApiResource) == 48);
static_assert(sizeof(ffxCreateContextDescUpscale) == 48 && sizeof(ffxDispatchDescUpscale) == 432);
static_assert(offsetof(ffxDispatchDescUpscale, motionVectors) == 120 && offsetof(ffxDispatchDescUpscale, jitterOffset) == 360);
static_assert(offsetof(ffxDispatchDescUpscale, reset) == 408);

using PfnFfxCreateContext = ffxReturnCode_t (*)(ffxContext*, ffxCreateContextDescHeader*, const ffxAllocationCallbacks*);
using PfnFfxDestroyContext = ffxReturnCode_t (*)(ffxContext*, const ffxAllocationCallbacks*);
using PfnFfxConfigure = ffxReturnCode_t (*)(ffxContext*, const ffxConfigureDescHeader*);
using PfnFfxQuery = ffxReturnCode_t (*)(ffxContext*, ffxQueryDescHeader*);
using PfnFfxDispatch = ffxReturnCode_t (*)(ffxContext*, const ffxDispatchDescHeader*);
