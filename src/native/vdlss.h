// Volta DLSS-NR runtime: executes the exported launch plans (vdlss/export.py) through the CUDA driver API.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(VD_BUILD_DLL)
#define VD_API __declspec(dllexport)
#elif defined(VD_USE_DLL)
#define VD_API __declspec(dllimport)
#else
#define VD_API
#endif

typedef struct VdEngine VdEngine;

enum { VD_TEMPORAL_OFF = 0, VD_TEMPORAL_ZERO = 1, VD_TEMPORAL_MOTION = 2 };
enum { VD_OUT_DELTA10 = 0, VD_OUT_BGRA8 = 1 };
enum { VD_SCHED_BLOCKING = 0, VD_SCHED_YIELD = 1, VD_SCHED_SPIN = 2 };

// Every call returns 0 on success; vd_last_error() describes the last failure of the calling thread.
VD_API const char* vd_last_error(void);

// device: CUDA ordinal, or -1 for the first sm_70 device.
VD_API int vd_create(const wchar_t* pack_path, int device, int sched, VdEngine** engine);
VD_API void vd_destroy(VdEngine* engine);
VD_API const char* vd_device_name(VdEngine* engine);
// Writes the 8-byte adapter LUID of the CUDA device (to match it against a DXGI adapter).
VD_API int vd_device_luid(VdEngine* engine, void* luid8);

VD_API int vd_plan_count(VdEngine* engine);
VD_API int vd_plan_size(VdEngine* engine, int index, int* width, int* height);
// Selects the plan for a processing resolution (allocates its device buffers, clears the history).
VD_API int vd_select(VdEngine* engine, int width, int height);

// Per-frame controls: style, tone, structure, intensity, blend_scale; fixed_noise (0/1).
VD_API int vd_set_param(VdEngine* engine, const char* name, float value);

// Page-locked staging memory of the selected plan: BGRA8 rows of width*4 bytes for input and output,
// two floats per pixel (normalised history-UV offsets) for motion.
// Both are double-buffered: vd_input() is the buffer the next vd_submit() will upload (it may be filled while
// a frame is running), vd_output() is the result of the last finished frame (it stays valid while the next runs).
VD_API void* vd_input(VdEngine* engine);
VD_API void* vd_output(VdEngine* engine);
VD_API void* vd_motion(VdEngine* engine);

// Uploads vd_input (and vd_motion), runs the network and downloads into vd_output; blocks until done.
// out_mode: VD_OUT_BGRA8 (finished frame) or VD_OUT_DELTA10 (R10G10B10A2, result - colour, 512 = 0, 511 per unit).
VD_API int vd_process(VdEngine* engine, int temporal, int out_mode, int reset);
// The same in two halves, so that the caller can do other work while the GPU runs.
VD_API int vd_submit(VdEngine* engine, int temporal, int out_mode, int reset);
VD_API int vd_finish(VdEngine* engine);
// 1 when the submitted frame is complete, 0 while it is running.
VD_API int vd_poll(VdEngine* engine);

// Host time from vd_submit to the return of vd_finish, and the time the GPU spent on the last finished frame
// (upload, network, download) measured on the device; the latter does not depend on when vd_finish was called.
VD_API double vd_last_ms(VdEngine* engine);
VD_API double vd_gpu_ms(VdEngine* engine);

// ---- In-process path: a D3D12 device on the same GPU shares two committed buffers and a fence. ----------
// The source buffer holds a copy of the game's back buffer, the destination buffer receives the result
// (source + upsampled delta) in the same layout. Nothing is copied through system memory.
enum { VD_FORMAT_BGRA8 = 0, VD_FORMAT_RGBA8 = 1, VD_FORMAT_RGB10A2 = 2 };
// What a shared frame does: run the network, pass the frame through (only the text bitmap is drawn), or apply
// the delta of the last VD_SHARED_FULL frame again (cheap; for frames between two network passes).
enum { VD_SHARED_FULL = 0, VD_SHARED_BYPASS = 1, VD_SHARED_REUSE = 2 };

typedef struct VdSharedFrame {
    int width, height;                  // of the image in both buffers
    int pitch;                          // bytes from one row to the next
    int format;                         // VD_FORMAT_*
    unsigned long long wait_value;      // the fence reaches this when the source buffer is ready
    unsigned long long signal_value;    // the fence is set to this when the destination buffer is ready
    int temporal;                       // VD_TEMPORAL_OFF or VD_TEMPORAL_ZERO
    int reset;
    int split_x;                        // > 0: columns left of it stay unprocessed (split-screen compare)
    int mode;                           // VD_SHARED_*
    int osd_x, osd_y;                   // top left corner of the text bitmap (vd_shared_set_osd)
} VdSharedFrame;

// A premultiplied BGRA8 bitmap (rows of width*4 bytes, at most VD_OSD_MAX_PIXELS pixels) that the following
// frames draw over the result; width 0 removes it.
enum { VD_OSD_MAX_PIXELS = 2048 * 256 };
VD_API int vd_shared_set_osd(VdEngine* engine, const void* pixels, int width, int height);

// slot 0 = source, 1 = destination. `handle` is the NT handle from ID3D12Device::CreateSharedHandle for a committed
// buffer (the caller may close it afterwards); allocation_bytes is its allocation size, bytes its width.
VD_API int vd_shared_import_buffer(VdEngine* engine, int slot, void* handle, unsigned long long allocation_bytes, unsigned long long bytes);
VD_API int vd_shared_import_fence(VdEngine* engine, void* handle);
VD_API void vd_shared_release(VdEngine* engine);
// Queues one frame at the selected plan's resolution and returns at once.
//   0   queued: the fence reaches signal_value when the destination buffer is complete
//   1   failed half-way: the fence will still reach signal_value, but the destination buffer must not be used
//  -1   failed: nothing will signal the fence, so the caller must not wait for signal_value
VD_API int vd_shared_submit(VdEngine* engine, const VdSharedFrame* frame);

// Testing: waits for everything submitted, then reads device memory back.
// what: 0 shared source, 1 shared destination, 2 network input (BGRA8), 3 delta (R10G10B10A2).
VD_API int vd_debug_read(VdEngine* engine, int what, void* destination, unsigned long long bytes);

#ifdef __cplusplus
}
#endif
