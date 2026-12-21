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

#ifdef VD_NR_LOOK
// Resolved settings: the caller expands "follow pass 1" before submitting.
enum { VD_MAX_PASSES = 4 };
typedef struct VdLookPass {
    float style, tone, structure, skin;   // encoded style (index / 128), other controls in [0,1]
} VdLookPass;
typedef struct VdLook {
    int count;
    float edit_strength, delta_passes;
    VdLookPass passes[VD_MAX_PASSES];
} VdLook;
VD_API int vd_set_look(VdEngine* engine, const VdLook* look);
#endif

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
// RGBA16F is four halves. Other formats use one 32-bit word per pixel.
enum { VD_FORMAT_BGRA8 = 0, VD_FORMAT_RGBA8 = 1, VD_FORMAT_RGB10A2 = 2, VD_FORMAT_RGBA16F = 3, VD_FORMAT_R11G11B10F = 4 };
// What the values of the two buffers mean. The network works on a display-referred SDR picture; HDR pixels are
// brought there and back around it (kernels/shared.cu), with white_nits as the light that becomes its 1.0.
//   VD_TRANSFER_SDR     sRGB, as it is (BGRA8, RGBA8, RGB10A2)
//   VD_TRANSFER_PQ      HDR10: ST.2084 code values, BT.2020 primaries (RGB10A2)
//   VD_TRANSFER_SCRGB   linear light, BT.709 primaries, 1.0 = 80 nits (RGBA16F)
// Scene colour (RGBA16F or R11G11B10F) is pre-exposed linear light. Its white argument is 80 * preExposure,
// reusing the linear transform in shared_down/apply without assuming a display white.
enum { VD_TRANSFER_SDR = 0, VD_TRANSFER_PQ = 1, VD_TRANSFER_SCRGB = 2, VD_TRANSFER_SCENE = 3 };
// What a shared frame does: run the network, pass the frame through (only the text bitmap is drawn), or apply
// the delta of the last VD_SHARED_FULL frame again (cheap; for frames between two network passes).
enum { VD_SHARED_FULL = 0, VD_SHARED_BYPASS = 1, VD_SHARED_REUSE = 2 };
// Optional current-to-previous motion vectors. Each component is a half or a float.
enum { VD_MOTION_NONE = 0, VD_MOTION_RG16F = 1, VD_MOTION_RG32F = 2 };

typedef struct VdSharedFrame {
    int width, height;                  // of the image in both buffers
    int pitch;                          // bytes from one row to the next
    int format;                         // VD_FORMAT_*
    unsigned long long wait_value;      // the fence reaches this when the source buffer is ready
    unsigned long long signal_value;    // the fence is set to this when the destination buffer is ready
    int temporal;                       // VD_TEMPORAL_* (MOTION falls back to ZERO without usable vectors)
    int reset;
    int split_x;                        // > 0: columns left of it stay unprocessed (split-screen compare)
    int mode;                           // VD_SHARED_*
    int osd_x, osd_y;                   // top left corner of the text bitmap (vd_shared_set_osd)
    int transfer;                       // VD_TRANSFER_*
    float white_nits;                   // HDR transfers: the reference white; <= 0 stands for 203
    // Only read for VD_TEMPORAL_MOTION. Slot 2 must be ready at wait_value on every frame, including
    // reuse frames. Set motion_format to VD_MOTION_NONE when the current frame has no vectors.
    int motion_width, motion_height;    // valid rectangle, copied to the origin of slot 2
    int motion_pitch, motion_format;    // bytes per row, VD_MOTION_*
    float motion_scale_x, motion_scale_y; // component * scale + bias = normalised offset to the previous frame
    float motion_bias_x, motion_bias_y;   // optional jitter correction in UV units
    // Optional device depth, R32_FLOAT, also in slot 2. Zero offset disables depth rejection.
    unsigned long long depth_offset;
    int depth_width, depth_height, depth_pitch, depth_inverted;
    float depth_bias;                    // near / (far - near), zero for an infinite far plane
    unsigned delta_pitch;                // nonzero exports the raw network delta to slot 3
} VdSharedFrame;

// The reference white of HDR pictures unless the caller knows better (ITU-R BT.2408).
#define VD_DEFAULT_WHITE_NITS 203.0f

// A premultiplied BGRA8 bitmap (rows of width*4 bytes, at most VD_OSD_MAX_PIXELS pixels) that the following
// frames draw over the result; width 0 removes it.
enum { VD_OSD_MAX_PIXELS = 2048 * 256 };
VD_API int vd_shared_set_osd(VdEngine* engine, const void* pixels, int width, int height);

// Returns 1 if the pack supports motion for shared frames, 0 for an older pack.
VD_API int vd_shared_supports_motion(VdEngine* engine);
VD_API int vd_shared_supports_depth(VdEngine* engine);
VD_API int vd_shared_supports_r11(VdEngine* engine);
// slot 0 = source, 1 = destination, 2 = motion and depth, 3 = delta. `handle` is the NT handle from ID3D12Device::CreateSharedHandle for a committed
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
// 4: accumulated UV offsets to the last full frame, float2 per processing pixel. (2,2) means invalid.
//    Zero everywhere when no offsets were used (including the first frame and resets).
VD_API int vd_debug_read(VdEngine* engine, int what, void* destination, unsigned long long bytes);

#ifdef __cplusplus
}
#endif
