#pragma once
#include "upscale_frame.h"
#include "motion_feed.h"
#ifdef VOLTA_FRAME_TRACE
#include "scene_apply.h"
#endif

// A read-only snapshot at Present. Borrowed API parameters have expired by this point.
struct ScheduledFrame {
    int route = NR_AUTO, backend = NR_AUTO;
    int stage = NR_BEFORE_FX;
    DXGI_FORMAT scene_format = DXGI_FORMAT_UNKNOWN;
    UINT motion_width = 0, motion_height = 0;
    UINT render_w = 0, render_h = 0, output_w = 0, output_h = 0;
    int frame_generation = -1; // unknown, off, on as reported by the native FFX adapter
    bool applied = false, ambiguous = false, failed = false;
    bool bound_input = false, depth_test = false;
    bool linear = false;
    float exposure = 1;
    UINT64 token = 0, delta_source = 0;
#ifdef VOLTA_FRAME_TRACE
    SceneMetrics metrics;
    unsigned dispatch_flags = 0;
    uintptr_t submit_queue = 0;
    unsigned motion_format = 0, color_format = 0, output_format = 0;
    unsigned texture_w = 0, texture_h = 0, depth_format = 0;
#endif
    MotionSnapshot vectors;
    Microsoft::WRL::ComPtr<ID3D12Resource> scene;
};

namespace NrScheduler {
void bind_dlss_provider(bool enabled);
void configure(ID3D12CommandQueue* queue, int route, int position, bool split, bool history, bool packed_hdr);
void invalidate();
void submitted(ID3D12CommandQueue* queue, ID3D12CommandList* list);
void discarded(ID3D12CommandList* list);
ScheduledFrame take(ID3D12CommandQueue* queue);
void finish(const ScheduledFrame& frame, ID3D12Resource* delta);
void suspend(ULONGLONG now); // Poll retirement on disabled frames. Never wait for the GPU.
void detach();
const char* name(int route);
}
