// Apply the last network delta to a private copy of the current D3D12 upscaler scene.
#pragma once
#include "d3d12_bridge.h"
#include <wrl/client.h>

#ifdef VOLTA_FRAME_TRACE
// Returned only after the recording slot's existing retirement fence has completed.
struct SceneMetrics {
    UINT64 token = 0;
    UINT samples = 0, rejected = 0;
    double gpu_ms = 0;
};
#endif

class SceneApply {
public:
    SceneApply() = default;
    SceneApply(SceneApply&&) = default;
    SceneApply& operator=(SceneApply&&) = default;

    // One instance per in-flight command list. Retains resources until reuse or destruction, so the
    // caller must first retire/discard the previous recording. All textures enter and leave in COMMON.
    // old_depth uses the current depth rectangle and projection. previous_scene is the unmodified
    // source of delta, at scene resolution and with its own pre-exposure.
    // Success sets a PSO and compute root signature/arguments, leaving descriptor heaps alone.
    // Failure records nothing. The caller can continue with the unmodified input.
    bool record(ID3D12GraphicsCommandList* list, ID3D12Resource* scene, ID3D12Resource* result,
                ID3D12Resource* delta, const BridgeMotion& motion, ID3D12Resource* old_depth,
                float pre_exposure, bool split, ID3D12Resource* previous_scene = nullptr,
                float previous_exposure = 1.0f);
#ifdef VOLTA_FRAME_TRACE
    SceneMetrics metrics(ID3D12CommandQueue* queue, UINT64 token);
#endif

private:
    template <class T> using Ptr = Microsoft::WRL::ComPtr<T>;
    bool prepare_pipeline(ID3D12Device* device);
    Ptr<ID3D12Device> device_;
    Ptr<ID3D12RootSignature> root_;
    Ptr<ID3D12PipelineState> pipeline_;
    Ptr<ID3D12Resource> image_, inputs_;
    Ptr<ID3D12Resource> scene_, result_, delta_, motion_, depth_, old_depth_, previous_scene_;
#ifdef VOLTA_FRAME_TRACE
    bool prepare_trace(ID3D12Device* device);
    Ptr<ID3D12QueryHeap> timestamps_;
    Ptr<ID3D12Resource> zero_, counters_;
    bool instrumented_ = false;
#endif
};
