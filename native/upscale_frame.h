// Borrowed graphics resources at a D3D12 upscaler call. Keep the v1 ABI POD across DLLs.
#pragma once
#include "d3d12_bridge.h"
#include <cstdint>

// NR_NATIVE is an output only. It never appears in the input-selection menu.
enum NrRoute : int { NR_AUTO = 0, NR_DLSS = 1, NR_FSR = 2, NR_XESS = 3, NR_PRESENT = 4, NR_NATIVE = 5 };
enum NrPosition : int { NR_BEFORE_FX = 0, NR_AFTER_FX = 1, NR_MARKER = 2, NR_PRE = 3, NR_POST = 4, NR_AUTOPOS = 5 };

struct UpscaleFrame {
    UINT bytes = sizeof(UpscaleFrame);
    int route = NR_AUTO;       // game input
    int backend = NR_AUTO;     // actual upscaler if known
    uintptr_t context = 0;     // identity, never dereferenced by the receiver
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12Resource* color = nullptr;
    ID3D12Resource* output = nullptr;
    D3D12_RESOURCE_STATES color_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    D3D12_RESOURCE_STATES output_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    UINT width = 0, height = 0, out_width = 0, out_height = 0;
    BridgeMotion motion{};     // state on entry, depth in NON_PIXEL_SHADER_RESOURCE
    float pre_exposure = 1.0f;
    float jitter_x = 0, jitter_y = 0;
    UINT color_x = 0, color_y = 0, output_x = 0, output_y = 0;
    BOOL hdr = FALSE;         // scene-linear float colour, never display scRGB
};

// No cross-module allocation. The reference protects the receiver through both callbacks.
class UpscaleAdapter {
    using Begin = UINT64 (WINAPI*)(const UpscaleFrame*, ID3D12Resource**);
    using End = void (WINAPI*)(UINT64, BOOL);
    HMODULE addon_ = nullptr;
    End end_ = nullptr;
    UINT64 token_ = 0;
public:
    UpscaleAdapter() = default;
    UpscaleAdapter(const UpscaleAdapter&) = delete;
    ~UpscaleAdapter() { end(false); }
    ID3D12Resource* begin(const UpscaleFrame& frame)
    {
        if (addon_ || !GetModuleHandleExW(0, L"volta-dlss5.addon64", &addon_)) return nullptr;
        const auto start = reinterpret_cast<Begin>(GetProcAddress(addon_, "VoltaBeginUpscaleD3D12"));
        end_ = reinterpret_cast<End>(GetProcAddress(addon_, "VoltaEndUpscaleD3D12"));
        ID3D12Resource* color = nullptr;
        if (start && end_) token_ = start(&frame, &color);
        return color;
    }
    bool connected() const { return end_ != nullptr && token_ != 0; }
    void end(bool success)
    {
        if (token_ && end_) end_(token_, success);
        if (addon_) FreeLibrary(addon_);
        addon_ = nullptr;
        token_ = 0;
    }
};
