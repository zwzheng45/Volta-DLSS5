#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "scene_apply.h"
#include "scene_apply_shader.h"
#include "gpu_resource_trace.h"

#include <d3dcompiler.h>
#include <cmath>
#include <cstring>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

// Same packing as Params in scene_apply_shader.h. All offsets and pitches count bytes.
struct Params {
    UINT width, height, scene_pitch, format;
    UINT delta_w, delta_h, delta_pitch, split_x;
    UINT mv_w, mv_h, mv_pitch, mv_offset;
    UINT depth_w, depth_h, depth_pitch, depth_offset;
    UINT previous_depth_offset, mv_bytes, inverted;
    float depth_bias;
    float scale_x, scale_y, bias_x, bias_y;
    float pre_exposure, previous_exposure;
    UINT previous_color_offset, previous_color_pitch;
};
static_assert(sizeof(Params) == 28 * sizeof(UINT));
static_assert(VD_FORMAT_BGRA8 == 0 && VD_FORMAT_RGBA8 == 1 && VD_FORMAT_RGB10A2 == 2 &&
              VD_FORMAT_RGBA16F == 3 && VD_FORMAT_R11G11B10F == 4, "match sceneFormat in scene_apply_shader.h");

struct Module {
    HMODULE handle;
    ~Module() { if (handle) FreeLibrary(handle); }
};

// Cache only the bytecode. Drop all compiler-owned blobs before unloading the DLLs, and keep
// device objects on the owning SceneApply instead of releasing them during DLL_PROCESS_DETACH.
struct Bytecode {
    std::vector<BYTE> shader, signature;
};

Bytecode compile_shader()
{
    Module compiler{LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)};
    Module runtime{LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)};
    if (!compiler.handle || !runtime.handle) return {};
    const auto compile = reinterpret_cast<decltype(&D3DCompile)>(GetProcAddress(compiler.handle, "D3DCompile"));
    const auto serialize = reinterpret_cast<decltype(&D3D12SerializeRootSignature)>(GetProcAddress(runtime.handle, "D3D12SerializeRootSignature"));
    if (!compile || !serialize) return {};
    ComPtr<ID3DBlob> shader, signature, errors;
    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;   // t0
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;   // u0
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants.Num32BitValues = sizeof(Params) / sizeof(UINT);
    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = 3;
    desc.pParameters = params;
    const D3D_SHADER_MACRO defines[] = {
#ifdef VOLTA_FRAME_TRACE
        {"VOLTA_SCENE_METRICS", "1"},
#endif
        {nullptr, nullptr}
    };
    if (FAILED(serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &signature, &errors)) ||
        FAILED(compile(kSceneApplyShader, sizeof(kSceneApplyShader) - 1, "scene_apply", defines, nullptr, "main", "cs_5_0",
                       D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &shader, &errors))) {
        if (errors) OutputDebugStringA(static_cast<const char*>(errors->GetBufferPointer()));
        return {};
    }
    auto bytes = [](ID3DBlob* data) {
        const auto* start = static_cast<const BYTE*>(data->GetBufferPointer());
        return std::vector<BYTE>(start, start + data->GetBufferSize());
    };
    return {bytes(shader.Get()), bytes(signature.Get())};
}

int scene_format(DXGI_FORMAT format)
{
    switch (format) {
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return VD_FORMAT_BGRA8;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return VD_FORMAT_RGBA8;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:   return VD_FORMAT_RGB10A2;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:  return VD_FORMAT_RGBA16F;
    case DXGI_FORMAT_R11G11B10_FLOAT:     return VD_FORMAT_R11G11B10F;
    default: return -1;
    }
}

bool plain_texture(const D3D12_RESOURCE_DESC& d)
{
    return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1 &&
           d.SampleDesc.Count == 1 && !(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
}

bool buffer(ID3D12Device* device, ComPtr<ID3D12Resource>& resource, UINT64 bytes, D3D12_RESOURCE_FLAGS flags)
{
    if (resource && resource->GetDesc().Width >= bytes) return true;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = flags;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON,
                                              nullptr, IID_PPV_ARGS(resource.ReleaseAndGetAddressOf())))) return false;
    gpu_resource_trace::tag(resource.Get(), flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS ?
                            "SceneApply.image" : "SceneApply.inputs");
    return true;
}

D3D12_RESOURCE_BARRIER change(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {resource, 0, before, after};
    return b;
}

// All supported formats have one plane of uncompressed pixels. Pack the active rectangles with
// D3D12's required row and placement alignments. The raw shader addresses are 32-bit byte offsets.
struct Region {
    D3D12_TEXTURE_COPY_LOCATION texture{}, linear{};
    D3D12_BOX box{};

    bool place(UINT64& cursor, ID3D12Resource* resource, const D3D12_RESOURCE_DESC& d, UINT bytes,
               UINT x = 0, UINT y = 0, UINT width = 0, UINT height = 0)
    {
        if (!plain_texture(d) || x >= d.Width || y >= d.Height || width > d.Width - x || height > d.Height - y) return false;
        if (!width) width = UINT(d.Width - x);
        if (!height) height = d.Height - y;
        texture.pResource = resource;
        texture.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        constexpr UINT64 align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        constexpr UINT row = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        const UINT pitch = (width * bytes + row - 1) & ~(row - 1);
        linear.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        linear.PlacedFootprint.Offset = (cursor + align - 1) & ~(align - 1);
        linear.PlacedFootprint.Footprint = {d.Format, width, height, 1, pitch};
        cursor = linear.PlacedFootprint.Offset + UINT64(pitch) * height;
        box = {x, y, 0, x + width, y + height, 1};
        return cursor <= UINT32_MAX;
    }

    UINT offset() const { return UINT(linear.PlacedFootprint.Offset); }
    UINT width() const { return box.right - box.left; }
    UINT height() const { return box.bottom - box.top; }
    UINT pitch() const { return linear.PlacedFootprint.Footprint.RowPitch; }
};

} // namespace

bool SceneApply::prepare_pipeline(ID3D12Device* device)
{
    if (device == device_.Get() && pipeline_) return true;
    static const Bytecode code = compile_shader();
    if (code.shader.empty()) return false;
    ComPtr<ID3D12RootSignature> root;
    if (FAILED(device->CreateRootSignature(0, code.signature.data(), code.signature.size(), IID_PPV_ARGS(&root)))) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root.Get();
    desc.CS = {code.shader.data(), code.shader.size()};
    ComPtr<ID3D12PipelineState> pipeline;
    if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline)))) return false;
    image_.Reset();
    inputs_.Reset();
#ifdef VOLTA_FRAME_TRACE
    timestamps_.Reset();
    counters_.Reset();
    zero_.Reset();
#endif
    device_ = device;
    pipeline_ = std::move(pipeline);
    root_ = std::move(root);
    return true;
}

#ifdef VOLTA_FRAME_TRACE
bool SceneApply::prepare_trace(ID3D12Device* device)
{
    if (timestamps_) return true;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Width = 24; // two uint32 counters, followed by two uint64 timestamps
    d.Height = d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST,
                 nullptr, IID_PPV_ARGS(counters_.ReleaseAndGetAddressOf())))) return false;
    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    d.Width = 8;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ,
                 nullptr, IID_PPV_ARGS(zero_.ReleaseAndGetAddressOf())))) return false;
    gpu_resource_trace::tag(counters_.Get(), "Trace.counters");
    gpu_resource_trace::tag(zero_.Get(), "Trace.zero");
    void* ptr = nullptr;
    const D3D12_RANGE empty{};
    if (FAILED(zero_->Map(0, &empty, &ptr))) return false;
    std::memset(ptr, 0, 8);
    zero_->Unmap(0, nullptr);
    const D3D12_QUERY_HEAP_DESC q{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
    return SUCCEEDED(device->CreateQueryHeap(&q, IID_PPV_ARGS(&timestamps_)));
}

SceneMetrics SceneApply::metrics(ID3D12CommandQueue* queue, UINT64 token)
{
    if (!instrumented_ || !token) return {};
    UINT64 frequency = 0;
    void* data = nullptr;
    if (FAILED(queue->GetTimestampFrequency(&frequency)) || !frequency ||
        FAILED(counters_->Map(0, nullptr, &data))) return {};
    struct { UINT count, rejected; UINT64 start, end; } result{};
    std::memcpy(&result, data, sizeof(result));
    const D3D12_RANGE empty{};
    counters_->Unmap(0, &empty);
    if (result.end < result.start || result.rejected > result.count) return {};
    return {token, result.count, result.rejected, 1000.0 * double(result.end - result.start) / frequency};
}
#endif

bool SceneApply::record(ID3D12GraphicsCommandList* list, ID3D12Resource* scene, ID3D12Resource* result,
                        ID3D12Resource* delta, const BridgeMotion& motion, ID3D12Resource* old_depth,
                        float pre_exposure, bool split, ID3D12Resource* previous_scene, float previous_exposure)
{
    if (!list || list->GetType() != D3D12_COMMAND_LIST_TYPE_DIRECT || !scene || !result || !delta || !motion.texture ||
        result == scene || result == delta || scene == delta || motion.reset || motion.state != D3D12_RESOURCE_STATE_COMMON ||
        !std::isfinite(motion.scale_x) || !std::isfinite(motion.scale_y) ||
        !std::isfinite(motion.bias_x) || !std::isfinite(motion.bias_y)) return false;
    const auto sd = scene->GetDesc(), rd = result->GetDesc(), dd = delta->GetDesc(), md = motion.texture->GetDesc();
    const int format = scene_format(sd.Format);
    const bool hdr = format == VD_FORMAT_RGBA16F || format == VD_FORMAT_R11G11B10F;
    if (format < 0 || !plain_texture(rd) || rd.Format != sd.Format || rd.Width != sd.Width || rd.Height != sd.Height ||
        (hdr && (!std::isfinite(pre_exposure) || pre_exposure <= 0)) || scene_format(dd.Format) != VD_FORMAT_RGB10A2 ||
        (md.Format != DXGI_FORMAT_R16G16_FLOAT && md.Format != DXGI_FORMAT_R32G32_FLOAT)) return false;

    Region parts[6]{};
    auto& color = parts[0];
    auto& diff = parts[1];
    auto& mv = parts[2];
    auto& z = parts[3];
    auto& old_z = parts[4];
    auto& previous = parts[5];
    UINT64 image_bytes = 0, input_bytes = 0;
    const UINT mv_bytes = md.Format == DXGI_FORMAT_R16G16_FLOAT ? 4 : 8;
    const UINT color_bytes = format == VD_FORMAT_RGBA16F ? 8 : 4;
    if (!color.place(image_bytes, scene, sd, color_bytes) || !diff.place(input_bytes, delta, dd, 4) ||
        !mv.place(input_bytes, motion.texture, md, mv_bytes, motion.x, motion.y, motion.width, motion.height)) return false;
    const bool depth = motion.depth && old_depth;
    if (depth) {
        const auto curr = motion.depth->GetDesc(), prev = old_depth->GetDesc();
        auto valid = [](DXGI_FORMAT f) { return f == DXGI_FORMAT_R32_FLOAT || f == DXGI_FORMAT_R32_TYPELESS; };
        if (motion.depth == old_depth || !valid(curr.Format) || !valid(prev.Format) ||
            !std::isfinite(motion.depth_bias) || motion.depth_bias < 0 ||
            !z.place(input_bytes, motion.depth, curr, 4, 0, 0, motion.depth_width, motion.depth_height) ||
            !old_z.place(input_bytes, old_depth, prev, 4, 0, 0, z.width(), z.height())) return false;
    }
    if (previous_scene) {
        const auto pd = previous_scene->GetDesc();
        if (previous_scene == scene || previous_scene == result || previous_scene == delta ||
            previous_scene == motion.texture || previous_scene == motion.depth || previous_scene == old_depth ||
            pd.Format != sd.Format || pd.Width != sd.Width || pd.Height != sd.Height ||
            (hdr && (!std::isfinite(previous_exposure) || previous_exposure <= 0 || previous_exposure > 65504)) ||
            !previous.place(input_bytes, previous_scene, pd, color_bytes)) return false;
    }
#ifdef VOLTA_FRAME_TRACE
    const UINT64 counter_offset = image_bytes;
    image_bytes += 8;
    if (image_bytes > UINT32_MAX) return false;
#endif
    ComPtr<ID3D12Device> device;
    if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))) || !prepare_pipeline(device.Get()) ||
        !buffer(device.Get(), image_, image_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
        !buffer(device.Get(), inputs_, input_bytes, D3D12_RESOURCE_FLAG_NONE)) return false;

    scene_ = scene;
    result_ = result;
    delta_ = delta;
    motion_ = motion.texture;
    depth_ = depth ? motion.depth : nullptr;
    old_depth_ = depth ? old_depth : nullptr;
    previous_scene_ = previous_scene;
    const Params params{
        color.width(), color.height(), color.pitch(), UINT(format),
        diff.width(), diff.height(), diff.pitch(), split ? color.width() / 2 : 0,
        mv.width(), mv.height(), mv.pitch(), mv.offset(),
        z.width(), z.height(), z.pitch(), z.offset(),
        old_z.offset(), mv_bytes, UINT(motion.depth_inverted), motion.depth_bias,
        motion.scale_x, motion.scale_y, motion.bias_x, motion.bias_y, pre_exposure,
        previous_exposure, previous.offset(), previous.pitch()
    };

    // Complete validation and allocation before recording. No game descriptor heaps or tables are bound.
    constexpr auto common = D3D12_RESOURCE_STATE_COMMON;
    constexpr auto src = D3D12_RESOURCE_STATE_COPY_SOURCE;
    constexpr auto dst = D3D12_RESOURCE_STATE_COPY_DEST;
    constexpr auto read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    constexpr auto write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    UINT count = depth ? 5 : 3;
    if (previous_scene) {
        if (!depth) parts[count] = previous;
        ++count;
    }
#ifdef VOLTA_FRAME_TRACE
    instrumented_ = prepare_trace(device.Get());
    if (instrumented_) list->EndQuery(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
#endif
    D3D12_RESOURCE_BARRIER barriers[8] = {change(image_.Get(), common, dst), change(inputs_.Get(), common, dst)};
    for (UINT i = 0; i < count; ++i)
        barriers[2 + i] = change(parts[i].texture.pResource, common, src);
    list->ResourceBarrier(2 + count, barriers);
#ifdef VOLTA_FRAME_TRACE
    if (instrumented_) list->CopyBufferRegion(image_.Get(), counter_offset, zero_.Get(), 0, 8);
#endif
    for (UINT i = 0; i < count; ++i) {
        Region& part = parts[i];
        part.linear.pResource = i == 0 ? image_.Get() : inputs_.Get();
        list->CopyTextureRegion(&part.linear, 0, 0, 0, &part.texture, &part.box);
        barriers[2 + i] = change(part.texture.pResource, src, common);
    }
    barriers[0] = change(image_.Get(), dst, write);
    barriers[1] = change(inputs_.Get(), dst, read);
    list->ResourceBarrier(2 + count, barriers);
    list->SetPipelineState(pipeline_.Get());
    list->SetComputeRootSignature(root_.Get());
    list->SetComputeRootShaderResourceView(0, inputs_->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(1, image_->GetGPUVirtualAddress());
    list->SetComputeRoot32BitConstants(2, sizeof(params) / sizeof(UINT), &params, 0);
    list->Dispatch((params.width + 15) / 16, (params.height + 15) / 16, 1);

    barriers[0] = change(image_.Get(), write, src);
    barriers[1] = change(inputs_.Get(), read, common);
    barriers[2] = change(result, common, dst);
    list->ResourceBarrier(3, barriers);
    D3D12_TEXTURE_COPY_LOCATION target{};
    target.pResource = result;
    target.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    list->CopyTextureRegion(&target, 0, 0, 0, &color.linear, nullptr);
#ifdef VOLTA_FRAME_TRACE
    if (instrumented_) list->CopyBufferRegion(counters_.Get(), 0, image_.Get(), counter_offset, 8);
#endif
    barriers[0] = change(image_.Get(), src, common);
    barriers[1] = change(result, dst, common);
    list->ResourceBarrier(2, barriers);
#ifdef VOLTA_FRAME_TRACE
    if (instrumented_) {
        list->EndQuery(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        list->ResolveQueryData(timestamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, counters_.Get(), 8);
    }
#endif
    return true;
}
