// Test host for the three public NGX D3D12 feature calls used by volta_ngx.
// The local test stub delegates evaluation to the host's real FSR/XeSS call.
// This does not implement OptiScaler or NVIDIA inference.
#pragma once
#include "d3d12_bridge.h"
#include <cstdio>
#include <cstring>

struct TestNgxParams {
    using Inner = bool (*)(ID3D12GraphicsCommandList*, const BridgeMotion&, ID3D12Resource*);
    Inner inner = nullptr;
    const BridgeMotion* motion = nullptr;
    ID3D12Resource *color = nullptr, *output = nullptr, *depth = nullptr;
    bool first = false;
    UINT calls = 0;
    ID3D12Resource* received = nullptr;

    // Same 17 Win64 slots as the parameter interface consumed in volta_ngx.cpp.
    virtual void set_ptr(const char*, void*) {}
    virtual void set_resource(const char* key, ID3D12Resource* value)
    {
        if (std::strcmp(key, "Color") == 0) color = value;
    }
    virtual void set_11(const char*, void*) {}
    virtual void set_int(const char*, int) {}
    virtual void set_uint(const char*, UINT) {}
    virtual void set_double(const char*, double) {}
    virtual void set_float(const char*, float) {}
    virtual void set_ull(const char*, UINT64) {}
    virtual UINT get_ptr(const char*, void**) const { return 0; }
    virtual UINT get_resource(const char* key, ID3D12Resource** result) const
    {
        if (!std::strcmp(key, "Color")) *result = color;
        else if (!std::strcmp(key, "Output")) *result = output;
        else if (!std::strcmp(key, "MotionVectors")) *result = motion->texture;
        else if (!std::strcmp(key, "Depth")) *result = depth;
        else return 0;
        return 1;
    }
    virtual UINT get_11(const char*, void**) const { return 0; }
    virtual UINT get_int(const char*, int*) const { return 0; }
    virtual UINT get_uint(const char* key, UINT* value) const
    {
        if (!std::strcmp(key, "Width")) *value = motion->width;
        else if (!std::strcmp(key, "Height")) *value = motion->height;
        else if (!std::strcmp(key, "OutWidth")) *value = motion->width * 2;
        else if (!std::strcmp(key, "OutHeight")) *value = motion->height * 2;
        else if (!std::strcmp(key, "DLSS.Feature.Create.Flags")) *value = 2; // low resolution MV
        else if (!std::strcmp(key, "Reset")) *value = first || motion->reset;
        else return 0;
        return 1;
    }
    virtual UINT get_double(const char*, double*) const { return 0; }
    virtual UINT get_float(const char* key, float* value) const
    {
        if (!std::strcmp(key, "MV.Scale.X")) *value = motion->scale_x * motion->width;
        else if (!std::strcmp(key, "MV.Scale.Y")) *value = motion->scale_y * motion->height;
        else if (!std::strcmp(key, "DLSS.Pre.Exposure")) *value = 1;
        else return 0;
        return 1;
    }
    virtual UINT get_ull(const char*, UINT64*) const { return 0; }
    virtual void reset() {}
};

using TestNgxProgress = void (*)(float, bool*);

struct TestNgx {
    HMODULE dll = nullptr;
    void* feature = nullptr;
    UINT (*create)(ID3D12GraphicsCommandList*, UINT, TestNgxParams*, void**) = nullptr;
    UINT (*evaluate)(ID3D12GraphicsCommandList*, const void*, TestNgxParams*, TestNgxProgress) = nullptr;
    UINT (*release)(void*) = nullptr;
    UINT frames = 0, replacements = 0;

    bool init()
    {
        dll = LoadLibraryW(L".\\volta_ngx.dll");
        if (!dll) return false;
        create = reinterpret_cast<decltype(create)>(GetProcAddress(dll, "NVSDK_NGX_D3D12_CreateFeature"));
        evaluate = reinterpret_cast<decltype(evaluate)>(GetProcAddress(dll, "NVSDK_NGX_D3D12_EvaluateFeature"));
        release = reinterpret_cast<decltype(release)>(GetProcAddress(dll, "NVSDK_NGX_D3D12_ReleaseFeature"));
        return create && evaluate && release;
    }

    bool dispatch(ID3D12GraphicsCommandList* list, const BridgeMotion& motion, ID3D12Resource* original,
                  ID3D12Resource* output, ID3D12Resource* depth, TestNgxParams::Inner inner)
    {
        TestNgxParams p;
        p.motion = &motion;
        p.color = original;
        p.output = output;
        p.depth = depth;
        p.inner = inner;
        p.first = frames == 0;
        if (!feature && (create(list, 1, &p, &feature) != 1 || !feature)) {
            std::fprintf(stderr, "NGX stub CreateFeature failed\n");
            return false;
        }
        const UINT code = evaluate(list, feature, &p, nullptr);
        if (code != 1 || p.calls != 1 || p.color != original || !p.received || (p.first && p.received != original)) {
            std::fprintf(stderr, "NGX stub EvaluateFeature failed: result %08x, callbacks %u, restored %d\n",
                         code, p.calls, int(p.color == original));
            return false;
        }
        ++frames;
        if (p.received != original) ++replacements;
        return true;
    }

    bool close()
    {
        if (!dll) return true;
        const bool ok = feature && release(feature) == 1;
        std::printf("NGX test stub: %u frames, one inner dispatch each, %u replaced inputs, release %d\n",
                    frames, replacements, int(ok));
        FreeLibrary(dll);
        return ok;
    }
};
