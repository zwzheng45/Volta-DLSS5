// Adapter for the ReShade D3D11 path. One shared texture carries the picture in both directions.
// The session owns the D3D12Bridge and shuts it down before releasing this adapter.
#pragma once
#include "d3d12_bridge.h"
#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

class D3D11Bridge {
public:
    static HRESULT adapter(ID3D11Device* device, IDXGIAdapter** out);
    bool init(ID3D11Device* device, BridgeLog log);
    void shutdown();
    ID3D12Device* device() const { return device12_.Get(); }
    ID3D12CommandQueue* queue() const { return queue_.Get(); }
    bool process(IDXGISwapChain* chain, D3D12Bridge& bridge, BridgeFrameOptions options);
    bool failed() const { return failed_; }

private:
    bool ensure_texture(const D3D11_TEXTURE2D_DESC& desc);
    bool check(HRESULT hr, const char* operation);

    HMODULE d3d12_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D11Device5> device11_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> context_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture11_;
    Microsoft::WRL::ComPtr<ID3D11Fence> fence11_;
    Microsoft::WRL::ComPtr<ID3D12Device> device12_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue_;
    Microsoft::WRL::ComPtr<ID3D12Resource> texture12_;
    Microsoft::WRL::ComPtr<ID3D12Fence> fence12_;
    UINT64 value_ = 0;
    D3D11_TEXTURE2D_DESC layout_{};
    BridgeLog log_ = nullptr;
    bool failed_ = false;
    bool unsupported_ = false;
};
