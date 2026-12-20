#include "d3d11_bridge.h"
#include <cstdio>

using Microsoft::WRL::ComPtr;

HRESULT D3D11Bridge::adapter(ID3D11Device* device, IDXGIAdapter** out)
{
    ComPtr<IDXGIDevice> dxgi;
    const HRESULT hr = device->QueryInterface(IID_PPV_ARGS(&dxgi));
    return FAILED(hr) ? hr : dxgi->GetAdapter(out);
}

bool D3D11Bridge::check(HRESULT hr, const char* operation)
{
    if (SUCCEEDED(hr)) return true;
    failed_ = true;
    char message[256];
    std::snprintf(message, sizeof(message), "D3D11: %s failed (0x%08lx)", operation, static_cast<unsigned long>(hr));
    if (log_) log_(message);
    return false;
}

bool D3D11Bridge::init(ID3D11Device* device, BridgeLog log)
{
    shutdown();
    log_ = log;
    ComPtr<IDXGIAdapter> gpu;
    if (!check(adapter(device, &gpu), "GetAdapter") ||
        !check(device->QueryInterface(IID_PPV_ARGS(&device11_)), "shared fences require ID3D11Device5")) return false;
    ComPtr<ID3D11DeviceContext> immediate;
    device->GetImmediateContext(&immediate);
    if (!check(immediate.As(&context_), "query ID3D11DeviceContext4")) return false;

    // Keep the game on its own D3D11 device. Only the GPU copy passes need a D3D12 queue.
    d3d12_ = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!check(d3d12_ ? S_OK : HRESULT_FROM_WIN32(GetLastError()), "load d3d12.dll")) return false;
    const auto create = reinterpret_cast<decltype(&D3D12CreateDevice)>(GetProcAddress(d3d12_, "D3D12CreateDevice"));
    if (!check(create ? create(gpu.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device12_)) : E_NOINTERFACE,
               "create a D3D12 device on the game's adapter")) return false;
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (!check(device12_->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue_)), "create copy queue") ||
        !check(device12_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence12_)), "create shared fence")) return false;
    HANDLE handle = nullptr;
    if (!check(device12_->CreateSharedHandle(fence12_.Get(), nullptr, GENERIC_ALL, nullptr, &handle), "share fence")) return false;
    const HRESULT hr = device11_->OpenSharedFence(handle, IID_PPV_ARGS(&fence11_));
    CloseHandle(handle);
    return check(hr, "open shared fence");
}

void D3D11Bridge::shutdown()
{
    if (context_) context_->Flush();
    texture11_.Reset();
    texture12_.Reset();
    fence11_.Reset();
    fence12_.Reset();
    context_.Reset();
    device11_.Reset();
    queue_.Reset();
    device12_.Reset();
    if (d3d12_) FreeLibrary(d3d12_);
    d3d12_ = nullptr;
    value_ = 0;
    failed_ = unsupported_ = false;
}

bool D3D11Bridge::ensure_texture(const D3D11_TEXTURE2D_DESC& desc)
{
    if (desc.SampleDesc.Count != 1 || desc.ArraySize != 1 || desc.MipLevels != 1 || !D3D12Bridge::supports_format(desc.Format)) {
        if (!unsupported_ && log_) log_("D3D11 needs a single-sampled BGRA8, RGBA8, RGB10A2 or RGBA16F back buffer");
        unsupported_ = true;
        return false;
    }
    unsupported_ = false;
    if (texture11_ && desc.Width == layout_.Width && desc.Height == layout_.Height && desc.Format == layout_.Format) return true;

    D3D12_RESOURCE_DESC tex{};
    tex.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    tex.Width = desc.Width;
    tex.Height = desc.Height;
    tex.DepthOrArraySize = tex.MipLevels = 1;
    tex.Format = desc.Format;
    tex.SampleDesc.Count = 1;
    tex.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    ComPtr<ID3D12Resource> resource;
    if (!check(device12_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &tex, D3D12_RESOURCE_STATE_COMMON,
                                                 nullptr, IID_PPV_ARGS(&resource)), "create shared texture")) return false;
    HANDLE handle = nullptr;
    if (!check(device12_->CreateSharedHandle(resource.Get(), nullptr, GENERIC_ALL, nullptr, &handle), "share texture")) return false;
    const HRESULT hr = device11_->OpenSharedResource1(handle, IID_PPV_ARGS(texture11_.ReleaseAndGetAddressOf()));
    CloseHandle(handle);
    if (!check(hr, "open shared texture")) return false;
    texture12_ = resource;
    layout_ = desc;
    return true;
}

bool D3D11Bridge::process(IDXGISwapChain* chain, D3D12Bridge& bridge, BridgeFrameOptions options)
{
    // D3D11 rotates the underlying allocations for flip swap chains. Buffer zero always names the current one.
    ComPtr<ID3D11Texture2D> back;
    if (!check(chain->GetBuffer(0, IID_PPV_ARGS(&back)), "get back buffer")) return false;
    D3D11_TEXTURE2D_DESC desc{};
    back->GetDesc(&desc);
    if (!ensure_texture(desc)) return false;
    context_->CopyResource(texture11_.Get(), back.Get());
    if (!check(context_->Signal(fence11_.Get(), ++value_), "signal source")) return false;
    context_->Flush();  // submit the signal before the other queue waits, even when this frame is dumped
    if (!check(queue_->Wait(fence12_.Get(), value_), "wait for source")) return false;
    options.state = D3D12_RESOURCE_STATE_COMMON;
    const bool processed = bridge.process(texture12_.Get(), options);
    // Return ownership even on a skipped pass. The next source copy must not overtake a previous read.
    if (!check(queue_->Signal(fence12_.Get(), ++value_), "signal result") ||
        !check(context_->Wait(fence11_.Get(), value_), "wait for result")) return false;
    if (processed) context_->CopyResource(back.Get(), texture11_.Get());
    return processed;
}
