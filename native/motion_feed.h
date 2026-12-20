// D3D12 motion and optional scene depth recorded by an upscaler, consumed together at Present.
#pragma once
#include "d3d12_bridge.h"
#include <wrl/client.h>

struct MotionSnapshot {
    BridgeMotion motion{};
    Microsoft::WRL::ComPtr<ID3D12Resource> texture;
    Microsoft::WRL::ComPtr<ID3D12Resource> depth;
};

namespace motion_feed {
void listen(ID3D12CommandQueue* queue);   // nullptr disables collection and forgets pending frames
void submitted(ID3D12CommandQueue* queue, ID3D12CommandList* list);
void discarded(ID3D12CommandList* list);
MotionSnapshot take(ID3D12CommandQueue* queue);
}
