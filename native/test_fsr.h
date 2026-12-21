// fakegame12 --motion-addon drives a stub, AMD FSR or Intel XeSS (tools/test_scene.py).
#pragma once
#include <cstdio>
#include <vector>
#include <wrl/client.h>
#include "d3d12_bridge.h"
#include "ffx_upscale_abi.h"
#include "test_xess.h"
#include "test_ngx.h"

// Test-only RGBA8 readback. All copies are ordered on the host's direct queue.
// The CPU maps the last copy only after that queue's final fence has completed.
struct SceneSample {
    Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};

    bool init(ID3D12Device* device, ID3D12Resource* texture)
    {
        const auto desc = texture->GetDesc();
        UINT64 bytes = 0;
        device->GetCopyableFootprints(&desc, 0, 1, 0, &layout, nullptr, nullptr, &bytes);
        D3D12_HEAP_PROPERTIES props{};
        props.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC target{};
        target.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        target.Width = bytes;
        target.Height = target.DepthOrArraySize = target.MipLevels = target.SampleDesc.Count = 1;
        target.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        return SUCCEEDED(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &target, D3D12_RESOURCE_STATE_COPY_DEST,
                                                          nullptr, IID_PPV_ARGS(&buffer)));
    }

    void record(ID3D12GraphicsCommandList* list, ID3D12Resource* source)
    {
        D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.pResource = source;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.pResource = buffer.Get();
        dst.PlacedFootprint = layout;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }

    bool save(const wchar_t* path)
    {
        void* mapped = nullptr;
        if (FAILED(buffer->Map(0, nullptr, &mapped))) return false;
        FILE* file = _wfopen(path, L"wb");
        bool ok = file != nullptr;
        for (UINT y = 0; ok && y < layout.Footprint.Height; ++y) {
            const auto* row = static_cast<unsigned char*>(mapped) + layout.Offset + size_t(y) * layout.Footprint.RowPitch;
            ok = std::fwrite(row, 4, layout.Footprint.Width, file) == layout.Footprint.Width;
        }
        if (file && std::fclose(file)) ok = false;
        const D3D12_RANGE no_writes{};
        buffer->Unmap(0, &no_writes);
        return ok;
    }
};

struct TestFsr {
    TestXeSS xess;
    TestNgx ngx;
    HMODULE provider = nullptr;
    ffxContext context = nullptr;
    PfnFfxDispatch dispatch = nullptr;
    PfnFfxDestroyContext destroy = nullptr;
    FfxApiFloatCoords2D jitter{};
    ffxOverrideVersion requested{};
    ffxCreateBackendDX12Desc backend{};
    ffxCreateContextDescUpscale up{};
    bool multiple = false;
    bool intermittent = false;
    bool depth_gap = false;
    unsigned dispatch_index = 0;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> unused_allocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> unused_list;

    bool real = false, first = true, occlusion = false, scene = false;
    SceneSample original, returned, initial_output, scene_output;
    Microsoft::WRL::ComPtr<ID3D12Resource> color, depth, output;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv{}, depth_rtv{};

    bool create_targets(ID3D12Device* device, const BridgeMotion& m)
    {
        D3D12_DESCRIPTOR_HEAP_DESC views{};
        views.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        views.NumDescriptors = 2;
        if (FAILED(device->CreateDescriptorHeap(&views, IID_PPV_ARGS(&heap)))) return false;
        rtv = depth_rtv = heap->GetCPUDescriptorHandleForHeapStart();
        depth_rtv.ptr += device->GetDescriptorHandleIncrementSize(views.Type);
        D3D12_HEAP_PROPERTIES props{};
        props.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = m.width;
        desc.Height = m.height;
        desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if (FAILED(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                   nullptr, IID_PPV_ARGS(&color)))) return false;
        device->CreateRenderTargetView(color.Get(), nullptr, rtv);
        desc.Format = DXGI_FORMAT_R32_FLOAT;
        if (FAILED(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                   nullptr, IID_PPV_ARGS(&depth)))) return false;
        device->CreateRenderTargetView(depth.Get(), nullptr, depth_rtv);
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.Width *= 2;
        desc.Height *= 2;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (FAILED(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                   nullptr, IID_PPV_ARGS(&output)))) return false;
        return !scene || (original.init(device, color.Get()) && returned.init(device, color.Get()) &&
                          initial_output.init(device, output.Get()) && scene_output.init(device, output.Get()));
    }

    bool init(ID3D12Device* device, const BridgeMotion& m)
    {
        if (m.x || m.y || !m.width || !m.height) return false;
        const bool intel = GetFileAttributesW(L"scene-xess.test") != INVALID_FILE_ATTRIBUTES;
        real = intel || GetFileAttributesW(L"real-fsr.test") != INVALID_FILE_ATTRIBUTES;
        scene = intel || GetFileAttributesW(L"scene-fsr.test") != INVALID_FILE_ATTRIBUTES;
        if (scene && (!real || m.width != 640 || m.height != 360)) return false;
        multiple = GetFileAttributesW(L"multiple-dispatch.test") != INVALID_FILE_ATTRIBUTES;
        intermittent = GetFileAttributesW(L"intermittent-fsr.test") != INVALID_FILE_ATTRIBUTES;
        if (intermittent) {
            if (real || !create_targets(device, m)) return false;
            depth_gap = GetFileAttributesW(L"depth-gap.test") != INVALID_FILE_ATTRIBUTES;
            // Model a successful recording for which the presenter never sees a submission.
            if (GetFileAttributesW(L"unsubmitted-fsr.test") != INVALID_FILE_ATTRIBUTES) {
                if (multiple || FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&unused_allocator))) ||
                    FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, unused_allocator.Get(), nullptr,
                                                     IID_PPV_ARGS(&unused_list))) || FAILED(unused_list->Close())) return false;
            }
            if (depth_gap) std::puts("intermittent FSR: depth-gap on a continuous stream");
            else std::printf("intermittent FSR: %s on even Present IDs\n", unused_list ? "unsubmitted" : multiple ? "multiple" : "single");
        }
        if (GetFileAttributesW(L"scene-ngx.test") != INVALID_FILE_ATTRIBUTES && (!scene || multiple || !ngx.init())) return false;
        if (intel) {
            provider = LoadLibraryW(L".\\libxess.dll");
            if (!provider) std::fprintf(stderr, "cannot load local libxess.dll: %lu\n", GetLastError());
            return provider && !multiple && xess.init(provider, device, m) && create_targets(device, m);
        }
        provider = LoadLibraryW(scene || intermittent ? L".\\amd_fidelityfx_dx12.dll" : L"custom\\VoltaFSR\\ffx\\volta_fsr.dll");
        if (!provider) return false;
        const auto create = reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(provider, "ffxCreateContext"));
        const auto query = reinterpret_cast<PfnFfxQuery>(GetProcAddress(provider, "ffxQuery"));
        const auto configure = reinterpret_cast<PfnFfxConfigure>(GetProcAddress(provider, "ffxConfigure"));
        dispatch = reinterpret_cast<PfnFfxDispatch>(GetProcAddress(provider, "ffxDispatch"));
        destroy = reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(provider, "ffxDestroyContext"));
        if (!create || !query || !configure || !dispatch || !destroy) return false;
        ffxQueryDescGetVersions versions{};
        versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        versions.device = device;
        uint64_t count = 0, version = 0;
        versions.outputCount = &count;
        const auto query_result = query(nullptr, &versions.header);
        if (real) {
            std::printf("FFX backend: version query returned %u, count %llu\n", query_result, count);
            if (multiple || query_result || !count || count > 256) return false;
            std::vector<uint64_t> ids(count);
            std::vector<const char*> names(count);
            versions.versionIds = ids.data();
            versions.versionNames = names.data();
            if (query(nullptr, &versions.header) || !count || count > ids.size()) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!names[i] || !*names[i]) return false;
                std::printf("FFX backend: version %llu (%s) id 0x%llx\n", i, names[i], ids[i]);
            }
            // real-fsr.test is either empty (version 0, flat depth) or "version_index occlusion".
            FILE* test = _wfopen(L"real-fsr.test", L"r");
            if (!test) return false;
            unsigned index = 0, stepped = 0;
            char extra = 0;
            const int fields = std::fscanf(test, "%u %u %c", &index, &stepped, &extra);
            const bool valid = !std::ferror(test) && (fields == EOF || fields == 2) && stepped <= 1;
            std::fclose(test);
            if (!valid || index >= count) {
                std::fprintf(stderr, "Invalid real-fsr.test: expected version index 0..%llu and occlusion 0 or 1\n", count - 1);
                return false;
            }
            occlusion = stepped != 0;
            requested = {{FFX_API_DESC_TYPE_OVERRIDE_VERSION, nullptr}, ids[index]};
            std::printf("FFX backend: selected version %u (%s), depth %s\n", index, names[index], occlusion ? "step (reversed Z)" : "flat");
            if (!create_targets(device, m)) return false;
        } else {
            if (query_result || count != 1) return false;
            versions.versionIds = &version;
            if (query(nullptr, &versions.header) || version != 0x564f4c5441) return false;
        }
        backend = {{FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12, real ? &requested.header : nullptr}, device};
        up.header = {FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, &backend.header};
        up.maxRenderSize = {m.width, m.height};
        up.maxUpscaleSize = {m.width * 2, m.height * 2};
        if (!real) up.flags = FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;
        else if (!scene) up.flags = 1u << 5; // Auto exposure. The fixed scene keeps unit exposure instead.
        if (occlusion) up.flags |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
        const auto code = create(&context, &up.header, nullptr);
        std::printf("FFX backend: ffxCreateContext returned %u\n", code);
        std::fflush(stdout);
        if (code || !context) return false;
        return real || configure(&context, nullptr) == 17;
    }

    bool close()
    {
        const bool outer_ok = ngx.close();
        const bool ok = xess.context ? xess.close() : !context || !destroy(&context, nullptr);
        unused_list.Reset();
        unused_allocator.Reset();
        original.buffer.Reset();
        returned.buffer.Reset();
        initial_output.buffer.Reset();
        scene_output.buffer.Reset();
        heap.Reset();
        output.Reset();
        color.Reset();
        depth.Reset();
        if (provider) FreeLibrary(provider);
        return outer_ok && ok;
    }
};

static TestFsr test_fsr;
static bool test_inner_dispatch(ID3D12GraphicsCommandList* list, const BridgeMotion& m, ID3D12Resource* color)
{
    if (test_fsr.xess.context) {
        const bool ok = test_fsr.xess.dispatch(list, m, test_fsr.first, color, test_fsr.depth.Get(), test_fsr.output.Get());
        test_fsr.first = false;
        return ok;
    }
    ffxDispatchDescUpscale desc{};
    desc.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    desc.commandList = list;
    desc.motionVectors.resource = m.texture;
    const UINT mv_format = m.texture->GetDesc().Format == DXGI_FORMAT_R16G16_FLOAT ? 18 : 6;
    desc.motionVectors.description = {FFX_API_RESOURCE_TYPE_TEXTURE2D, mv_format, m.width, m.height, 1, 1, 0, 0};
    desc.motionVectors.state = FFX_API_RESOURCE_STATE_COMPUTE_READ;
    desc.renderSize = {m.width, m.height};
    desc.upscaleSize = {m.width * 2, m.height * 2};
    desc.motionVectorScale = {m.width * m.scale_x, m.height * m.scale_y};
    test_fsr.jitter.x += m.bias_x * m.width;
    test_fsr.jitter.y += m.bias_y * m.height;
    desc.jitterOffset = test_fsr.jitter;
    desc.reset = m.reset || test_fsr.first;
    if (test_fsr.real || test_fsr.intermittent) {
        // FFX surface format 10 is RGBA8 UNORM.
        desc.color = {color, {FFX_API_RESOURCE_TYPE_TEXTURE2D, 10, m.width, m.height, 1, 1, 0, 1}, FFX_API_RESOURCE_STATE_COMPUTE_READ};
        desc.depth = {test_fsr.depth.Get(), {FFX_API_RESOURCE_TYPE_TEXTURE2D, FFX_API_SURFACE_FORMAT_R32_FLOAT, m.width, m.height, 1, 1, 0, 1},
                      FFX_API_RESOURCE_STATE_COMPUTE_READ};
        desc.output = {test_fsr.output.Get(), {FFX_API_RESOURCE_TYPE_TEXTURE2D, 10, m.width * 2, m.height * 2, 1, 1, 0, 2}, 2};
        desc.frameTimeDelta = 1000.0f / 60;
        desc.preExposure = desc.viewSpaceToMetersFactor = 1.0f;
        // Match OptiScaler's FFXFeatureDx12::EvaluateInternal defaults for reversed Z.
        desc.cameraNear = test_fsr.occlusion ? 1000.0f : 0.1f;
        desc.cameraFar = test_fsr.occlusion ? 0.1f : 1000.0f;
        desc.cameraFovAngleVertical = 1.0f;
        if (test_fsr.depth_gap) {
            // Keep motion valid. Start without depth, acquire it, then drop it for a long
            // interval (absent, then invalid near/far) and again for one isolated frame.
            const unsigned id = ++test_fsr.dispatch_index;
            if (id <= 110 || (id >= 121 && id <= 140) || id == 175 || id == 181) desc.depth = {};
            if (id >= 141 && id <= 160) desc.cameraFar = desc.cameraNear;
            if (id == 181 || (id >= 191 && id <= 210)) desc.reset = true;
            if (id >= 241 && id <= 260) desc.output = {};
        }
    }
    // Present 300 deliberately becomes ambiguous after the first dispatch has applied a valid projection.
    if ((test_fsr.multiple || test_fsr.dispatch_index == 300) &&
        test_fsr.dispatch(&test_fsr.context, &desc.header) != FFX_API_RETURN_OK) return false;
    const auto code = test_fsr.dispatch(&test_fsr.context, &desc.header);
    if (code) std::fprintf(stderr, "ffxDispatch returned %u\n", code);
    else if (test_fsr.real && test_fsr.first) std::printf("real FSR dispatch succeeded\n");
    test_fsr.first = false;
    return code == FFX_API_RETURN_OK;
}

static bool test_fsr_dispatch(ID3D12GraphicsCommandList* list, const BridgeMotion& m)
{
    if (auto* unused = test_fsr.unused_list.Get()) {
        // The previous recording was never submitted. Its allocator is safe to reset.
        if (FAILED(test_fsr.unused_allocator->Reset()) || FAILED(unused->Reset(test_fsr.unused_allocator.Get(), nullptr))) return false;
        const bool ok = test_inner_dispatch(unused, m, test_fsr.color.Get());
        return SUCCEEDED(unused->Close()) && ok;
    }
    if (!test_fsr.ngx.dll) return test_inner_dispatch(list, m, test_fsr.color.Get());
    return test_fsr.ngx.dispatch(list, m, test_fsr.color.Get(), test_fsr.output.Get(), test_fsr.depth.Get(), test_inner_dispatch);
}
