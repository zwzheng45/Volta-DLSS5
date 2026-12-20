// D3D12 XeSS-SR scene fixture. Match the public Win64 ABI used by volta_xess.cpp.
// https://github.com/intel/xess/tree/de0fb9c1c510661c571164e1418ceca8101dab69/inc/xess
#pragma once
#include "d3d12_bridge.h"
#include <cstddef>
#include <cstdio>

struct TestXeSS {
    struct Extent { UINT x, y; };
    struct Init {
        Extent output;
        UINT quality, flags, node, visibility;
        ID3D12Heap* temp_buffer;
        UINT64 buffer_offset;
        ID3D12Heap* temp_texture;
        UINT64 texture_offset;
        ID3D12PipelineLibrary* pipeline;
    };
    struct Execute {
        ID3D12Resource *color, *velocity, *depth, *exposure, *mask, *output;
        float jitter_x, jitter_y, exposure_scale;
        UINT reset, width, height;
        Extent color_base, motion_base, depth_base, mask_base, reserved, output_base;
        ID3D12DescriptorHeap* heap;
        UINT heap_offset;
    };
    static_assert(sizeof(Init) == 64 && offsetof(Init, flags) == 12);
    static_assert(sizeof(Execute) == 136 && offsetof(Execute, color_base) == 72 && offsetof(Execute, heap) == 120);

    using Create = int (*)(ID3D12Device*, void**);
    using Query = int (*)(void*, const Extent*, int, Extent*);
    using Legacy = int (*)(void*, bool);
    using Initialize = int (*)(void*, const Init*);
    void* context = nullptr;
    int (*execute)(void*, ID3D12GraphicsCommandList*, const Execute*) = nullptr;
    int (*destroy)(void*) = nullptr;

    bool init(HMODULE dll, ID3D12Device* device, const BridgeMotion& m)
    {
        const auto create = reinterpret_cast<Create>(GetProcAddress(dll, "xessD3D12CreateContext"));
        const auto query = reinterpret_cast<Query>(GetProcAddress(dll, "xessGetInputResolution"));
        const auto legacy = reinterpret_cast<Legacy>(GetProcAddress(dll, "xessForceLegacyScaleFactors"));
        const auto initialize = reinterpret_cast<Initialize>(GetProcAddress(dll, "xessD3D12Init"));
        execute = reinterpret_cast<decltype(execute)>(GetProcAddress(dll, "xessD3D12Execute"));
        destroy = reinterpret_cast<decltype(destroy)>(GetProcAddress(dll, "xessDestroyContext"));
        if (!create || !query || !initialize || !execute || !destroy) return false;
        const int created = create(device, &context);
        std::printf("xessD3D12CreateContext returned %d\n", created);
        if (created || !context) return false;

        Init p{};
        p.output = {m.width * 2, m.height * 2};
        p.flags = 64; // XESS_INIT_FLAG_LDR_INPUT_COLOR, low-resolution velocities and depth
        auto select = [&](int quality) {
            Extent size{};
            const int code = query(context, &p.output, quality, &size);
            std::printf("xessGetInputResolution quality %d returned %d, input %ux%u\n", quality, code, size.x, size.y);
            if (code || size.x != m.width || size.y != m.height) return false;
            p.quality = UINT(quality);
            return true;
        };
        // Balanced uses 2x on recent runtimes. Legacy Performance also uses 2x.
        if (!select(102) && !select(101) && (!legacy || legacy(context, true) || !select(101))) {
            std::fprintf(stderr, "XeSS does not report the required %ux%u input\n", m.width, m.height);
            return false;
        }
        const int code = initialize(context, &p);
        std::printf("xessD3D12Init returned %d, quality %u, %ux%u -> %ux%u\n",
                    code, p.quality, m.width, m.height, p.output.x, p.output.y);
        return !code;
    }

    bool dispatch(ID3D12GraphicsCommandList* list, const BridgeMotion& m, bool first,
                  ID3D12Resource* color, ID3D12Resource* depth, ID3D12Resource* output)
    {
        Execute p{};
        p.color = color;
        p.velocity = m.texture;
        p.depth = depth;
        p.output = output;
        p.exposure_scale = 1;
        p.reset = first || m.reset;
        p.width = m.width;
        p.height = m.height;
        const int code = execute(context, list, &p);
        if (code) std::fprintf(stderr, "xessD3D12Execute returned %d\n", code);
        else if (first) std::printf("real XeSS dispatch succeeded\n");
        return !code;
    }

    bool close()
    {
        const int code = destroy(context);
        context = nullptr;
        std::printf("xessDestroyContext returned %d\n", code);
        return !code;
    }
};
