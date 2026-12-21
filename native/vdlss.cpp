// Volta DLSS-NR runtime: pack loader and plan executor on the CUDA driver API.
#include "vdlss.h"

#include "cuda_api.h"
#ifdef VD_NR_LOOK
#include "nr_look_cubin.h"
#endif

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_error;
CudaApi cu;

int fail(const std::string& message)
{
    g_error = message;
    return -1;
}

int check(CUresult result, const char* what)
{
    if (result == 0) return 0;
    const char* name = nullptr;
    if (cu.cuGetErrorName) cu.cuGetErrorName(result, &name);
    return fail(std::string(what) + ": " + (name ? name : "CUDA error") + " (" + std::to_string(result) + ")");
}

struct Arg {
    char kind = 0;          // w weight, b buffer, i/l/f constants, P integer parameter, Q float parameter
    int index = 0;
    uint64_t value = 0;
};

struct Launch {
    int module = 0;
    std::string function;
    CUfunction fn = nullptr;
    unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1}, shared = 0;
    std::vector<Arg> args;
};

struct BufferDesc {
    size_t bytes = 0;
    std::string name;
};

struct Plan {
    int hp = 0, wp = 0, hn = 0, wn = 0;
    std::vector<BufferDesc> buffers;
    std::map<std::string, std::vector<Launch>> sections;
};

struct Param {
    std::string name;
    bool is_int = false;
    float value = 0;
};

double seconds_since(const LARGE_INTEGER& start)
{
    LARGE_INTEGER now, frequency;
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&frequency);
    return double(now.QuadPart - start.QuadPart) / double(frequency.QuadPart);
}

}  // namespace

struct VdEngine {
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUevent event_start = nullptr, event_end = nullptr;
    double gpu_ms = 0;
    std::string device_name;
    char luid[8] = {};
    std::vector<CUmodule> modules;
    std::vector<std::string> module_names;
    // in-process path: buffers and a fence shared with a D3D12 device on the same GPU
    CUfunction fn_shared_down = nullptr, fn_shared_down_r11 = nullptr, fn_shared_apply = nullptr;
    CUfunction fn_motion = nullptr, fn_history_fix = nullptr, fn_reproject = nullptr;
    CUfunction fn_motion_depth = nullptr;
    enum { kSharedSlots = 4 };
    CUexternalMemory shared_memory[kSharedSlots] = {};
    CUdeviceptr shared_ptr[kSharedSlots] = {};
    unsigned long long shared_bytes[kSharedSlots] = {};
    CUexternalSemaphore shared_fence = nullptr;
    // buf_motion always contains the latest offsets. A second buffer is only needed when tracing a
    // previous reuse frame's field while computing the next one.
    CUdeviceptr motion_spare = 0;
    bool motion_active = false, motion_accumulating = false, motion_readable = false;
    CUdeviceptr depth_planes = 0;   // two consecutive processing-resolution inverse depth maps
    int depth_index = 0;
    bool depth_active = false;
    // Device time of shared frames. The caller submits a frame before the GPU has finished the previous one, so
    // one pair of events would be recorded again before it could be read: every frame in flight has its own pair.
    enum { kTimingRing = 8 };
    CUevent timing_start[kTimingRing] = {}, timing_end[kTimingRing] = {};
    bool timing_pending[kTimingRing] = {};
    int timing_next = 0;
    bool delta_valid = false;           // the delta buffer holds the result of a full frame of the selected plan
    CUdeviceptr osd_device = 0;         // text bitmap drawn over shared frames
    void* osd_host[2] = {nullptr, nullptr};
    int osd_slot = 0, osd_w = 0, osd_h = 0;
    std::vector<CUdeviceptr> weights;
    std::vector<Plan> plans;
    std::vector<Param> params;
    Plan* plan = nullptr;
    CUgraphExec net_graph = nullptr;
    std::vector<CUdeviceptr> buffers;
    int buf_input = -1, buf_output = -1, buf_motion = -1, buf_features = -1;
#ifdef VD_NR_LOOK
    VdLook look{1, 1.0f, 0.0f, {{0, 1, 1, 1}}};
    int buf_head = -1, buf_history = -1;
    CUfunction look_prep = nullptr, look_compose = nullptr;
    CUdeviceptr intermediate = 0, pass_history[VD_MAX_PASSES - 1] = {};
    int param_blend_scale = -1, param_intensity = -1;

    bool custom_look() const
    {
        return look.count > 1 || look.passes[0].skin != 1.0f || look.edit_strength != 1.0f || look.delta_passes != 0.0f;
    }
#endif
    // Two page-locked input and output buffers: the caller may fill the next input and still read the
    // previous output while a frame is running.
    void* host_inputs[2] = {nullptr, nullptr};
    void* host_outputs[2] = {nullptr, nullptr};
    int input_slot = 0;       // filled by the caller for the next submit
    int flight_slot = 0;      // output buffer of the frame that is running
    int ready_slot = 0;       // output buffer of the last finished frame
    void* host_motion = nullptr;
    bool history_valid = false;
    bool fixed_noise = false;
    int frame_index = 0;
    bool pending = false;
    LARGE_INTEGER started{};
    double last_ms = 0;

    int param_index(const std::string& name, bool is_int)
    {
        for (size_t i = 0; i < params.size(); i++)
            if (params[i].name == name) return int(i);
        params.push_back({name, is_int, 0.0f});
        return int(params.size() - 1);
    }
};

namespace {

struct Scope {
    bool ok;
    explicit Scope(VdEngine* e) { ok = cu.cuCtxPushCurrent_v2(e->ctx) == 0; }
    ~Scope()
    {
        if (ok) {
            CUcontext previous;
            cu.cuCtxPopCurrent_v2(&previous);
        }
    }
};

void clear_shared_history(VdEngine* e)
{
    e->history_valid = e->delta_valid = false;
    e->motion_active = e->motion_accumulating = e->motion_readable = false;
    e->depth_active = false;
    e->frame_index = 0;
}

void release_plan(VdEngine* e)
{
    if (e->net_graph) {
        cu.cuGraphExecDestroy(e->net_graph);
        e->net_graph = nullptr;
    }
    for (CUdeviceptr p : e->buffers)
        if (p) cu.cuMemFree_v2(p);
    e->buffers.clear();
#ifdef VD_NR_LOOK
    e->buf_head = e->buf_history = -1;
    for (CUdeviceptr& history : e->pass_history) {
        if (history) cu.cuMemFree_v2(history);
        history = 0;
    }
    if (e->intermediate) cu.cuMemFree_v2(e->intermediate);
    e->intermediate = 0;
#endif
    if (e->motion_spare) cu.cuMemFree_v2(e->motion_spare);
    e->motion_spare = 0;
    if (e->depth_planes) cu.cuMemFree_v2(e->depth_planes);
    e->depth_planes = 0;
    for (int i = 0; i < 2; i++) {
        if (e->host_inputs[i]) cu.cuMemFreeHost(e->host_inputs[i]);
        if (e->host_outputs[i]) cu.cuMemFreeHost(e->host_outputs[i]);
        e->host_inputs[i] = e->host_outputs[i] = nullptr;
    }
    if (e->host_motion) cu.cuMemFreeHost(e->host_motion);
    e->host_motion = nullptr;
    e->input_slot = e->flight_slot = e->ready_slot = 0;
    e->plan = nullptr;
    e->buf_input = e->buf_output = e->buf_motion = e->buf_features = -1;
    clear_shared_history(e);
    e->pending = false;
}

int parse_pack(VdEngine* e, const std::vector<char>& file)
{
    if (file.size() < 16 || std::memcmp(file.data(), "VDLSSPK1", 8) != 0) return fail("not a VDLSS pack file");
    uint64_t manifest_bytes = 0;
    std::memcpy(&manifest_bytes, file.data() + 8, 8);
    if (16 + manifest_bytes > file.size()) return fail("truncated pack file");
    const size_t base = (16 + size_t(manifest_bytes) + 15) / 16 * 16;
    std::istringstream manifest(std::string(file.data() + 16, size_t(manifest_bytes)));
    std::string line;
    Plan* plan = nullptr;
    std::vector<Launch>* section = nullptr;
    while (std::getline(manifest, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream in(line);
        std::string record;
        in >> record;
        if (record == "model") {
            continue;
        } else if (record == "param") {
            std::string name, kind;
            float value = 0;
            in >> name >> kind >> value;
            const int index = e->param_index(name, kind == "i");
            e->params[index].is_int = kind == "i";
            e->params[index].value = value;
#ifdef VD_NR_LOOK
            if (name == "blend_scale") e->param_blend_scale = index;
            if (name == "intensity") e->param_intensity = index;
#endif
        } else if (record == "module" || record == "weight") {
            size_t index = 0, offset = 0, size = 0;
            std::string name;
            in >> index >> offset >> size >> name;
            if (base + offset + size > file.size()) return fail("pack blob out of range");
            const char* data = file.data() + base + offset;
            if (record == "module") {
                if (index != e->modules.size()) return fail("module records out of order");
                CUmodule module = nullptr;
                if (check(cu.cuModuleLoadData(&module, data), "cuModuleLoadData")) return -1;
                e->modules.push_back(module);
                e->module_names.push_back(name);
                if (name == "shared") {
                    // The kernel names carry the version of their argument lists. A pack with another version
                    // still serves the staging path (vd_submit); vd_shared_submit then says what is wrong.
                    if (cu.cuModuleGetFunction(&e->fn_shared_down, module, "shared_down_v2") != 0) e->fn_shared_down = nullptr;
                    if (cu.cuModuleGetFunction(&e->fn_shared_down_r11, module, "shared_down_r11_v1") != 0) e->fn_shared_down_r11 = nullptr;
                    if (cu.cuModuleGetFunction(&e->fn_shared_apply, module, "shared_apply_v2") != 0) e->fn_shared_apply = nullptr;
                    if (cu.cuModuleGetFunction(&e->fn_motion, module, "shared_motion_v2") != 0) e->fn_motion = nullptr;
                    if (cu.cuModuleGetFunction(&e->fn_motion_depth, module, "shared_motion_depth_v1") != 0) e->fn_motion_depth = nullptr;
                    if (cu.cuModuleGetFunction(&e->fn_history_fix, module, "shared_history_fix_v1") != 0) e->fn_history_fix = nullptr;
                    if (cu.cuModuleGetFunction(&e->fn_reproject, module, "shared_reproject_v1") != 0) e->fn_reproject = nullptr;
                }
            } else {
                if (index != e->weights.size()) return fail("weight records out of order");
                CUdeviceptr ptr = 0;
                if (check(cu.cuMemAlloc_v2(&ptr, size ? size : 16), "cuMemAlloc (weights)")) return -1;
                e->weights.push_back(ptr);
                if (size && check(cu.cuMemcpyHtoD_v2(ptr, data, size), "cuMemcpyHtoD (weights)")) return -1;
            }
        } else if (record == "plan") {
            e->plans.emplace_back();
            plan = &e->plans.back();
            in >> plan->hp >> plan->wp >> plan->hn >> plan->wn;
            section = nullptr;
        } else if (record == "buffer") {
            if (!plan) return fail("buffer record outside a plan");
            size_t index = 0;
            BufferDesc desc;
            in >> index >> desc.bytes >> desc.name;
            if (index != plan->buffers.size()) return fail("buffer records out of order");
            plan->buffers.push_back(desc);
        } else if (record == "section") {
            if (!plan) return fail("section record outside a plan");
            std::string name;
            in >> name;
            section = &plan->sections[name];
        } else if (record == "launch") {
            if (!section) return fail("launch record outside a section");
            Launch launch;
            size_t count = 0;
            in >> launch.module >> launch.function >> launch.grid[0] >> launch.grid[1] >> launch.grid[2] >> launch.block[0] >>
                launch.block[1] >> launch.block[2] >> launch.shared >> count;
            if (launch.module < 0 || size_t(launch.module) >= e->modules.size() || count > 32) return fail("bad launch record");
            for (size_t i = 0; i < count; i++) {
                std::string token;
                in >> token;
                if (token.size() < 2) return fail("bad launch argument");
                Arg arg;
                const std::string rest = token.substr(1);
                switch (token[0]) {
                case 'w': arg.kind = 'w'; arg.index = std::stoi(rest); break;
                case 'b': arg.kind = 'b'; arg.index = std::stoi(rest); break;
                case 'i': { arg.kind = 'i'; const int32_t v = int32_t(std::stoll(rest)); std::memcpy(&arg.value, &v, 4); break; }
                case 'l': { arg.kind = 'l'; const int64_t v = std::stoll(rest); std::memcpy(&arg.value, &v, 8); break; }
                case 'f': { arg.kind = 'f'; const uint32_t v = uint32_t(std::stoul(rest, nullptr, 16)); std::memcpy(&arg.value, &v, 4); break; }
                case 'p': {
                    if (rest.size() < 3 || rest[1] != ':') return fail("bad parameter argument");
                    const bool is_int = rest[0] == 'i';
                    arg.kind = is_int ? 'P' : 'Q';
                    arg.index = e->param_index(rest.substr(2), is_int);
                    break;
                }
                default: return fail("unknown launch argument kind");
                }
                launch.args.push_back(arg);
            }
            if (!in) return fail("truncated launch record");
            section->push_back(std::move(launch));
        } else if (record == "endplan") {
            plan = nullptr;
            section = nullptr;
        } else {
            return fail("unknown pack record: " + record);
        }
    }
    return 0;
}

int run_section(VdEngine* e, const std::string& name)
{
    auto it = e->plan->sections.find(name);
    if (it == e->plan->sections.end()) return fail("the plan has no section " + name);
    for (Launch& launch : it->second) {
        uint64_t slots[32];
        void* pointers[32];
        for (size_t i = 0; i < launch.args.size(); i++) {
            const Arg& arg = launch.args[i];
            slots[i] = 0;
            switch (arg.kind) {
            case 'w': slots[i] = e->weights[size_t(arg.index)]; break;
            case 'b': slots[i] = e->buffers[size_t(arg.index)]; break;
            case 'P': { const int32_t v = int32_t(e->params[size_t(arg.index)].value); std::memcpy(&slots[i], &v, 4); break; }
            case 'Q': { const float v = e->params[size_t(arg.index)].value; std::memcpy(&slots[i], &v, 4); break; }
            default: slots[i] = arg.value; break;
            }
            pointers[i] = &slots[i];
        }
        if (check(cu.cuLaunchKernel(launch.fn, launch.grid[0], launch.grid[1], launch.grid[2], launch.block[0], launch.block[1],
                                    launch.block[2], launch.shared, e->stream, pointers, nullptr),
                  ("cuLaunchKernel " + launch.function).c_str()))
            return -1;
    }
    return 0;
}

// Shared by the two ways of feeding a frame: decides how the history is used and stamps the frame index.
int begin_frame(VdEngine* e, int temporal, int reset)
{
    if (reset) {
        e->history_valid = false;
        e->frame_index = 0;
    }
    for (Param& p : e->params)
        if (p.name == "frame_index") p.value = e->fixed_noise ? 0.0f : float(e->frame_index);
    if (temporal == VD_TEMPORAL_OFF || !e->history_valid) return 0;
    return temporal == VD_TEMPORAL_MOTION ? 2 : 1;
}

// One thread per element, 256 threads per block.
int launch_flat(VdEngine* e, CUfunction fn, unsigned long long elements, void** arguments, const char* what)
{
    const unsigned blocks = unsigned((elements + 255) / 256);
    return check(cu.cuLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, e->stream, arguments, nullptr), what);
}

// The captured graph only reads features and writes the head. Both the pack's
// frame kernels and the extended ones can therefore run the same graph.
int run_net(VdEngine* e, CUdeviceptr offsets)
{
    if (offsets) {
        Plan& p = *e->plan;
        CUdeviceptr features = e->buffers[size_t(e->buf_features)];
        void* fix[] = {&offsets, &features, &p.hp, &p.wp, &p.hn, &p.wn};
        if (launch_flat(e, e->fn_history_fix, size_t(p.hn) * p.wn, fix, "cuLaunchKernel shared_history_fix")) return -1;
    }
    return e->net_graph ? check(cu.cuGraphLaunch(e->net_graph, e->stream), "cuGraphLaunch net") : run_section(e, "net");
}

#ifdef VD_NR_LOOK
// Allocate before waiting on a shared fence. Retain the high-water allocation
// until the plan changes so the render loop never frees in-flight buffers.
int prepare_look(VdEngine* e)
{
    if (!e->custom_look()) return 0;
    const Plan& p = *e->plan;
    const size_t pixels = size_t(p.hp) * p.wp, net = size_t(p.hn) * p.wn;
    auto fits = [&](int index, size_t bytes) { return index >= 0 && p.buffers[size_t(index)].bytes >= bytes; };
    if (e->param_blend_scale < 0 || e->param_intensity < 0) return fail("the pack lacks NR blend parameters");
    if (!fits(e->buf_features, net * 32) || !fits(e->buf_head, net * 8) || !fits(e->buf_history, pixels * 8) ||
        !fits(e->buf_input, pixels * 4) || !fits(e->buf_output, pixels * 4))
        return fail("the pack lacks the frame buffers for NR look controls");
    if (!e->look_prep) {
        CUmodule module = nullptr;
        if (check(cu.cuModuleLoadData(&module, kNrLookCubin), "cuModuleLoadData (NR look)")) return -1;
        CUfunction prep = nullptr, compose = nullptr;
        if (check(cu.cuModuleGetFunction(&prep, module, "prep"), "NR look prep") ||
            check(cu.cuModuleGetFunction(&compose, module, "compose"), "NR look compose")) {
            cu.cuModuleUnload(module);
            return -1;
        }
        e->modules.push_back(module);
        e->look_prep = prep;
        e->look_compose = compose;
    }
    if (e->look.count > 1 && !e->intermediate &&
        check(cu.cuMemAlloc_v2(&e->intermediate, pixels * 4), "cuMemAlloc (NR intermediate)")) return -1;
    for (int i = 1; i < e->look.count; ++i) {
        CUdeviceptr& history = e->pass_history[i - 1];
        if (!history && check(cu.cuMemAlloc_v2(&history, pixels * 8), "cuMemAlloc (NR pass history)")) return -1;
    }
    return 0;
}

int run_look(VdEngine* e, int prep, int out_mode, CUdeviceptr offsets)
{
    Plan& p = *e->plan;
    VdLook& look = e->look;
    CUdeviceptr input = e->buffers[size_t(e->buf_input)], color = input;
    CUdeviceptr features = e->buffers[size_t(e->buf_features)], head = e->buffers[size_t(e->buf_head)];
    CUdeviceptr motion = prep == 2 ? e->buffers[size_t(e->buf_motion)] : 0;
    int frame = e->fixed_noise ? 0 : e->frame_index, temporal = int(prep != 0);
    float blend_scale = e->params[size_t(e->param_blend_scale)].value;
    for (int i = 0; i < look.count; ++i) {
        VdLookPass& pass = look.passes[i];
        CUdeviceptr history = i ? e->pass_history[i - 1] : e->buffers[size_t(e->buf_history)];
        void* args[] = {&color, &history, &motion, &features, &p.hp, &p.wp, &p.hn, &p.wn, &frame,
                        &pass.style, &pass.tone, &pass.structure, &prep, &pass.skin};
        if (launch_flat(e, e->look_prep, size_t(p.hn) * p.wn, args, "NR look prep") || run_net(e, offsets)) return -1;

        // Alternate two BGRA surfaces, always finishing in the plan output.
        // Keep the original intact to blend the whole stack exactly once.
        const int remaining = look.count - 1 - i;
        CUdeviceptr dst = remaining % 2 ? e->intermediate : e->buffers[size_t(e->buf_output)];
        CUdeviceptr original = remaining ? 0 : input;
        float intensity = remaining ? 1.0f : e->params[size_t(e->param_intensity)].value;
        int mode = remaining ? int(VD_OUT_BGRA8) : out_mode;
        void* compose[] = {&head, &color, &features, &history, &dst, &p.hp, &p.wp, &p.wn, &intensity, &blend_scale,
                           &temporal, &mode, &original, &look.edit_strength, &look.delta_passes};
        if (launch_flat(e, e->look_compose, size_t(p.hp) * p.wp, compose, "NR look compose")) return -1;
        color = dst;
    }
    return 0;
}
#endif

int run_passes(VdEngine* e, int prep, int out_mode, CUdeviceptr offsets)
{
#ifdef VD_NR_LOOK
    if (e->custom_look()) return run_look(e, prep, out_mode, offsets);
#endif
    if (run_section(e, "prep" + std::to_string(prep)) || run_net(e, offsets)) return -1;
    return run_section(e, std::string("compose") + (prep ? "1" : "0") + std::to_string(out_mode));
}

void release_shared(VdEngine* e)
{
    clear_shared_history(e);
    for (int i = 0; i < VdEngine::kSharedSlots; i++) {
        if (e->shared_ptr[i]) cu.cuMemFree_v2(e->shared_ptr[i]);
        if (e->shared_memory[i]) cu.cuDestroyExternalMemory(e->shared_memory[i]);
        e->shared_ptr[i] = 0;
        e->shared_memory[i] = nullptr;
        e->shared_bytes[i] = 0;
    }
    if (e->shared_fence) cu.cuDestroyExternalSemaphore(e->shared_fence);
    e->shared_fence = nullptr;
    for (bool& pending : e->timing_pending) pending = false;
}

bool motion_available(VdEngine* e, const VdSharedFrame* f)
{
    if (f->temporal != VD_TEMPORAL_MOTION || !vd_shared_supports_motion(e) || !e->shared_ptr[2]) return false;
    if (f->motion_format != VD_MOTION_RG16F && f->motion_format != VD_MOTION_RG32F) return false;
    if (f->motion_width <= 0 || f->motion_height <= 0 || f->motion_pitch <= 0 || f->motion_pitch % 4 ||
        !std::isfinite(f->motion_scale_x) || !std::isfinite(f->motion_scale_y) ||
        !std::isfinite(f->motion_bias_x) || !std::isfinite(f->motion_bias_y)) return false;
    const size_t row = size_t(f->motion_width) * (f->motion_format == VD_MOTION_RG16F ? 4 : 8);
    return row <= size_t(f->motion_pitch) && size_t(f->motion_height - 1) * size_t(f->motion_pitch) + row <= e->shared_bytes[2];
}

bool depth_available(VdEngine* e, const VdSharedFrame* f)
{
    if (!e->fn_motion_depth || !f->depth_offset || f->depth_offset % 4 || f->depth_offset > e->shared_bytes[2] ||
        f->depth_offset < size_t(f->motion_height) * size_t(f->motion_pitch) ||
        f->depth_width <= 0 || f->depth_height <= 0 || f->depth_pitch <= 0 || f->depth_pitch % 4 ||
        !std::isfinite(f->depth_bias) || f->depth_bias < 0.0f) return false;
    const size_t row = size_t(f->depth_width) * sizeof(float);
    const size_t bytes = size_t(f->depth_height - 1) * size_t(f->depth_pitch) + row;
    return row <= size_t(f->depth_pitch) && bytes <= e->shared_bytes[2] - f->depth_offset;
}

}  // namespace

extern "C" {

const char* vd_last_error(void) { return g_error.c_str(); }

int vd_create(const wchar_t* pack_path, int device, int sched, VdEngine** engine)
{
    *engine = nullptr;
    std::string error;
    if (!cuda_load(cu, error)) return fail(error);
    if (check(cu.cuInit(0), "cuInit")) return -1;
    int count = 0;
    if (check(cu.cuDeviceGetCount(&count), "cuDeviceGetCount")) return -1;
    if (count <= 0) return fail("no CUDA device");
    CUdevice dev = 0;
    if (device < 0) {
        device = 0;
        for (int i = 0; i < count; i++) {
            CUdevice candidate = 0;
            int major = 0, minor = 0;
            if (cu.cuDeviceGet(&candidate, i) == 0 &&
                cu.cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, candidate) == 0 &&
                cu.cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, candidate) == 0 && major == 7 && minor == 0) {
                device = i;
                break;
            }
        }
    }
    if (device >= count) return fail("CUDA device ordinal out of range");
    if (check(cu.cuDeviceGet(&dev, device), "cuDeviceGet")) return -1;

    std::vector<char> file;
    {
        std::ifstream in(std::filesystem::path(pack_path), std::ios::binary | std::ios::ate);
        if (!in) return fail("cannot open the pack file");
        const std::streamoff size = in.tellg();
        file.resize(size_t(size));
        in.seekg(0);
        in.read(file.data(), size);
        if (!in) return fail("cannot read the pack file");
    }

    auto* e = new VdEngine();
    char name[128] = {};
    cu.cuDeviceGetName(name, int(sizeof(name)) - 1, dev);
    e->device_name = name;
    unsigned node_mask = 0;
    cu.cuDeviceGetLuid(e->luid, &node_mask, dev);
    const unsigned flags = sched == VD_SCHED_SPIN ? CU_CTX_SCHED_SPIN : sched == VD_SCHED_YIELD ? CU_CTX_SCHED_YIELD : CU_CTX_SCHED_BLOCKING_SYNC;
    if (check(cu.cuCtxCreate_v2(&e->ctx, flags, dev), "cuCtxCreate")) {
        delete e;
        return -1;
    }
    int status = parse_pack(e, file);
    if (!status) status = check(cu.cuStreamCreate(&e->stream, 0), "cuStreamCreate");
    if (!status) status = check(cu.cuEventCreate(&e->event_start, 0), "cuEventCreate");
    if (!status) status = check(cu.cuEventCreate(&e->event_end, 0), "cuEventCreate");
    for (int i = 0; i < VdEngine::kTimingRing && !status; i++) {
        status = check(cu.cuEventCreate(&e->timing_start[i], 0), "cuEventCreate");
        if (!status) status = check(cu.cuEventCreate(&e->timing_end[i], 0), "cuEventCreate");
    }
    CUcontext previous;
    cu.cuCtxPopCurrent_v2(&previous);
    if (status) {
        const std::string message = g_error;
        vd_destroy(e);
        g_error = message;
        return -1;
    }
    *engine = e;
    return 0;
}

void vd_destroy(VdEngine* e)
{
    if (!e) return;
    if (e->ctx) {
        {
            Scope scope(e);
            if (e->stream) cu.cuStreamSynchronize(e->stream);
            release_shared(e);
            release_plan(e);
            if (e->osd_device) cu.cuMemFree_v2(e->osd_device);
            for (void* p : e->osd_host)
                if (p) cu.cuMemFreeHost(p);
            for (CUdeviceptr p : e->weights) cu.cuMemFree_v2(p);
            for (CUmodule m : e->modules) cu.cuModuleUnload(m);
            if (e->event_start) cu.cuEventDestroy_v2(e->event_start);
            if (e->event_end) cu.cuEventDestroy_v2(e->event_end);
            for (CUevent event : e->timing_start)
                if (event) cu.cuEventDestroy_v2(event);
            for (CUevent event : e->timing_end)
                if (event) cu.cuEventDestroy_v2(event);
            if (e->stream) cu.cuStreamDestroy_v2(e->stream);
        }
        cu.cuCtxDestroy_v2(e->ctx);
    }
    delete e;
}

const char* vd_device_name(VdEngine* e) { return e->device_name.c_str(); }

int vd_device_luid(VdEngine* e, void* luid8)
{
    std::memcpy(luid8, e->luid, 8);
    return 0;
}

int vd_plan_count(VdEngine* e) { return int(e->plans.size()); }

int vd_plan_size(VdEngine* e, int index, int* width, int* height)
{
    if (index < 0 || size_t(index) >= e->plans.size()) return fail("plan index out of range");
    *width = e->plans[size_t(index)].wp;
    *height = e->plans[size_t(index)].hp;
    return 0;
}

int vd_select(VdEngine* e, int width, int height)
{
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    Plan* found = nullptr;
    for (Plan& plan : e->plans)
        if (plan.wp == width && plan.hp == height) found = &plan;
    if (!found) return fail("the pack has no plan for " + std::to_string(width) + "x" + std::to_string(height));
    if (e->stream) cu.cuStreamSynchronize(e->stream);
    release_plan(e);
    e->plan = found;
    e->buffers.assign(found->buffers.size(), 0);
    for (size_t i = 0; i < found->buffers.size(); i++) {
        const BufferDesc& desc = found->buffers[i];
        if (check(cu.cuMemAlloc_v2(&e->buffers[i], desc.bytes ? desc.bytes : 16), "cuMemAlloc (buffers)")) return -1;
        if (check(cu.cuMemsetD8_v2(e->buffers[i], 0, desc.bytes), "cuMemsetD8")) return -1;
        if (desc.name == "input") e->buf_input = int(i);
        if (desc.name == "output") e->buf_output = int(i);
        if (desc.name == "motion") e->buf_motion = int(i);
        if (desc.name == "features") e->buf_features = int(i);
#ifdef VD_NR_LOOK
        if (desc.name == "head") e->buf_head = int(i);
        if (desc.name == "history") e->buf_history = int(i);
#endif
    }
    if (e->buf_input < 0 || e->buf_output < 0) return fail("the plan lacks its input or output buffer");
    std::map<std::pair<int, std::string>, CUfunction> functions;
    for (auto& [name, launches] : found->sections) {
        for (Launch& launch : launches) {
            auto key = std::make_pair(launch.module, launch.function);
            auto it = functions.find(key);
            if (it == functions.end()) {
                CUfunction fn = nullptr;
                if (check(cu.cuModuleGetFunction(&fn, e->modules[size_t(launch.module)], launch.function.c_str()), "cuModuleGetFunction")) return -1;
                it = functions.emplace(key, fn).first;
            }
            launch.fn = it->second;
            for (const Arg& arg : launch.args) {
                if (arg.kind == 'w' && size_t(arg.index) >= e->weights.size()) return fail("launch refers to a missing weight");
                if (arg.kind == 'b' && size_t(arg.index) >= e->buffers.size()) return fail("launch refers to a missing buffer");
            }
        }
    }
    const size_t pixels = size_t(width) * size_t(height);
    for (int i = 0; i < 2; i++) {
        if (check(cu.cuMemAllocHost_v2(&e->host_inputs[i], pixels * 4), "cuMemAllocHost")) return -1;
        if (check(cu.cuMemAllocHost_v2(&e->host_outputs[i], pixels * 4), "cuMemAllocHost")) return -1;
        std::memset(e->host_inputs[i], 0, pixels * 4);
        std::memset(e->host_outputs[i], 0, pixels * 4);
    }
    if (e->buf_motion >= 0 && check(cu.cuMemAllocHost_v2(&e->host_motion, pixels * 8), "cuMemAllocHost")) return -1;
    if (e->host_motion) std::memset(e->host_motion, 0, pixels * 8);

    // Capture the static "net" section (160+ kernels, zero per-frame params) into a CUDA Graph to eliminate WDDM launch overhead.
    auto net_it = found->sections.find("net");
    if (net_it != found->sections.end() && !net_it->second.empty()) {
        bool has_dynamic_param = false;
        for (const Launch& l : net_it->second) {
            for (const Arg& a : l.args) {
                if (a.kind == 'P' || a.kind == 'Q') { has_dynamic_param = true; break; }
            }
            if (has_dynamic_param) break;
        }
        if (!has_dynamic_param && cu.cuStreamBeginCapture_v2(e->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == 0) {
            const int rc = run_section(e, "net");
            CUgraph graph = nullptr;
            if (cu.cuStreamEndCapture(e->stream, &graph) == 0 && graph) {
                if (rc == 0) {
                    CUgraphExec exec = nullptr;
                    if (cu.cuGraphInstantiateWithFlags(&exec, graph, 0) == 0 && exec) {
                        cu.cuGraphUpload(exec, e->stream);
                        cu.cuStreamSynchronize(e->stream);
                        e->net_graph = exec;
                    }
                }
                cu.cuGraphDestroy(graph);
            }
        }
    }
    return 0;
}

int vd_set_param(VdEngine* e, const char* name, float value)
{
    const std::string key = name;
    if (key == "fixed_noise") {
        e->fixed_noise = value != 0.0f;
        return 0;
    }
    for (Param& p : e->params) {
        if (p.name == key) {
            p.value = value;
#ifdef VD_NR_LOOK
            if (key == "style") e->look.passes[0].style = value;
            if (key == "tone") e->look.passes[0].tone = value;
            if (key == "structure") e->look.passes[0].structure = value;
#endif
            return 0;
        }
    }
    return fail("unknown parameter " + key);
}

#ifdef VD_NR_LOOK
int vd_set_look(VdEngine* e, const VdLook* look)
{
    auto valid = [](float x, float upper) { return x >= 0.0f && x <= upper; };
    if (!look || look->count < 1 || look->count > VD_MAX_PASSES ||
        !valid(look->edit_strength, 2) || !valid(look->delta_passes, 3)) return fail("invalid NR look settings");
    bool reset = e->look.count != look->count;
    for (int i = 0; i < look->count; ++i) {
        const VdLookPass& pass = look->passes[i];
        if (!valid(pass.style, 2.0f / 128) || !valid(pass.skin, 1) || !valid(pass.structure, 1) || !valid(pass.tone, 1))
            return fail("invalid NR pass settings");
        reset |= e->look.passes[i].style != pass.style;
    }
    const VdLookPass& first = look->passes[0];
    if (vd_set_param(e, "style", first.style) || vd_set_param(e, "tone", first.tone) ||
        vd_set_param(e, "structure", first.structure)) return -1;
    if (reset) clear_shared_history(e);
    e->look = *look;
    return 0;
}
#endif

void* vd_input(VdEngine* e) { return e->host_inputs[e->input_slot]; }
void* vd_output(VdEngine* e) { return e->host_outputs[e->ready_slot]; }
void* vd_motion(VdEngine* e) { return e->host_motion; }

int vd_submit(VdEngine* e, int temporal, int out_mode, int reset)
{
    if (!e->plan) return fail("no plan selected");
    if (e->pending) return fail("the previous frame was not finished");
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    if (e->motion_active) clear_shared_history(e);
    e->delta_valid = false; // the staging path overwrites the last shared delta
#ifdef VD_NR_LOOK
    if (prepare_look(e)) return -1;
#endif
    int prep = begin_frame(e, temporal, reset);
    if (prep == 2 && e->buf_motion < 0) return fail("the plan has no motion input");
    const size_t pixels = size_t(e->plan->wp) * size_t(e->plan->hp);
    QueryPerformanceCounter(&e->started);
    if (check(cu.cuEventRecord(e->event_start, e->stream), "cuEventRecord")) return -1;
    if (check(cu.cuMemcpyHtoDAsync_v2(e->buffers[size_t(e->buf_input)], e->host_inputs[e->input_slot], pixels * 4, e->stream), "upload")) return -1;
    if (prep == 2 && check(cu.cuMemcpyHtoDAsync_v2(e->buffers[size_t(e->buf_motion)], e->host_motion, pixels * 8, e->stream), "upload motion"))
        return -1;
    if (run_passes(e, prep, out_mode, 0)) return -1;
    e->flight_slot = e->ready_slot ^ 1;
    if (check(cu.cuMemcpyDtoHAsync_v2(e->host_outputs[e->flight_slot], e->buffers[size_t(e->buf_output)], pixels * 4, e->stream), "download"))
        return -1;
    if (check(cu.cuEventRecord(e->event_end, e->stream), "cuEventRecord")) return -1;
    cu.cuStreamQuery(e->stream);        // WDDM batches launches: this hands the whole frame to the GPU now
    e->input_slot ^= 1;
    e->pending = true;
    e->history_valid = true;
    e->frame_index++;
    return 0;
}

int vd_finish(VdEngine* e)
{
    if (!e->pending) return 0;
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    const int status = check(cu.cuStreamSynchronize(e->stream), "cuStreamSynchronize");
    e->pending = false;
    e->ready_slot = e->flight_slot;
    e->last_ms = seconds_since(e->started) * 1e3;
    float gpu_ms = 0;
    if (!status && cu.cuEventElapsedTime(&gpu_ms, e->event_start, e->event_end) == 0) e->gpu_ms = gpu_ms;
    return status;
}

int vd_poll(VdEngine* e)
{
    if (!e->pending) return 1;
    Scope scope(e);
    return cu.cuStreamQuery(e->stream) == 0 ? 1 : 0;
}

int vd_process(VdEngine* e, int temporal, int out_mode, int reset)
{
    if (vd_submit(e, temporal, out_mode, reset)) return -1;
    return vd_finish(e);
}

double vd_last_ms(VdEngine* e) { return e->last_ms; }
double vd_gpu_ms(VdEngine* e) { return e->gpu_ms; }

int vd_shared_supports_r11(VdEngine* e)
{
    return e && e->fn_shared_down_r11 && e->fn_shared_apply;
}

int vd_shared_supports_motion(VdEngine* e)
{
    if (!e || !e->fn_motion || !e->fn_history_fix || !e->fn_reproject) return 0;
    if (!e->plan) return 1;
    const Plan& p = *e->plan;
    return e->buf_motion >= 0 && e->buf_features >= 0 && p.sections.count("prep2") &&
           p.buffers[size_t(e->buf_motion)].bytes >= size_t(p.hp) * size_t(p.wp) * 8 &&
           p.buffers[size_t(e->buf_features)].bytes >= size_t(p.hn) * size_t(p.wn) * 32;
}

int vd_shared_supports_depth(VdEngine* e)
{
    return vd_shared_supports_motion(e) && e->fn_motion_depth;
}

int vd_shared_import_buffer(VdEngine* e, int slot, void* handle, unsigned long long allocation_bytes, unsigned long long bytes)
{
    if (slot < 0 || slot >= VdEngine::kSharedSlots) return fail("shared buffer slot out of range");
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    cu.cuStreamSynchronize(e->stream);
    if (e->shared_ptr[slot]) cu.cuMemFree_v2(e->shared_ptr[slot]);
    if (e->shared_memory[slot]) cu.cuDestroyExternalMemory(e->shared_memory[slot]);
    e->shared_ptr[slot] = 0;
    e->shared_memory[slot] = nullptr;
    e->shared_bytes[slot] = 0;
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc{};
    desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
    desc.handle.win32.handle = handle;
    desc.size = allocation_bytes;
    desc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
    if (check(cu.cuImportExternalMemory(&e->shared_memory[slot], &desc), "cuImportExternalMemory")) return -1;
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC buffer{};
    buffer.size = bytes;
    if (check(cu.cuExternalMemoryGetMappedBuffer(&e->shared_ptr[slot], e->shared_memory[slot], &buffer), "cuExternalMemoryGetMappedBuffer")) return -1;
    e->shared_bytes[slot] = bytes;
    return 0;
}

int vd_shared_import_fence(VdEngine* e, void* handle)
{
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    cu.cuStreamSynchronize(e->stream);
    if (e->shared_fence) cu.cuDestroyExternalSemaphore(e->shared_fence);
    e->shared_fence = nullptr;
    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC desc{};
    desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE;
    desc.handle.win32.handle = handle;
    return check(cu.cuImportExternalSemaphore(&e->shared_fence, &desc), "cuImportExternalSemaphore");
}

void vd_shared_release(VdEngine* e)
{
    Scope scope(e);
    if (!scope.ok) return;
    cu.cuStreamSynchronize(e->stream);
    release_shared(e);
}

int vd_shared_submit(VdEngine* e, const VdSharedFrame* f)
{
    if (!e->plan) return fail("no plan selected");
    if (!e->fn_shared_down || !e->fn_shared_apply)
        return fail("the model pack was exported by another version of Volta DLSS 5 (it lacks the shared-buffer kernels of this one): export it again");
    if (!e->shared_ptr[0] || !e->shared_ptr[1] || !e->shared_fence) return fail("shared buffers or fence not imported");
    const int pixel_bytes = f->format == VD_FORMAT_RGBA16F ? 8 : 4;
    if (f->width <= 0 || f->height <= 0 || f->pitch < f->width * pixel_bytes || f->format < 0 || f->format > VD_FORMAT_R11G11B10F)
        return fail("bad shared frame description");
    // each transfer has the formats it comes in
    const bool packed = f->format == VD_FORMAT_R11G11B10F;
    if (packed && !vd_shared_supports_r11(e)) return fail("rebuild the model pack for R11G11B10F scenes");
    const bool pairing = f->transfer == VD_TRANSFER_SDR ? f->format <= VD_FORMAT_RGB10A2
                         : f->transfer == VD_TRANSFER_PQ ? f->format == VD_FORMAT_RGB10A2
                         : f->transfer == VD_TRANSFER_SCRGB ? f->format == VD_FORMAT_RGBA16F
                         : f->transfer == VD_TRANSFER_SCENE && (packed || f->format == VD_FORMAT_RGBA16F);
    if (!pairing) return fail("this pixel format does not go with this transfer function");
    const unsigned long long needed = (unsigned long long)f->pitch * (unsigned long long)(f->height - 1) +
                                      (unsigned long long)f->width * (unsigned long long)pixel_bytes;
    if (needed > e->shared_bytes[0] || needed > e->shared_bytes[1]) return fail("the shared buffers are smaller than the frame");
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    for (int i = 0; i < VdEngine::kTimingRing; i++) {                  // frames that have finished since the last call,
        const int slot = (e->timing_next + i) % VdEngine::kTimingRing;  // oldest first: the newest one is reported
        if (!e->timing_pending[slot] || cu.cuEventQuery(e->timing_end[slot]) != 0) continue;
        float ms = 0;
        if (cu.cuEventElapsedTime(&ms, e->timing_start[slot], e->timing_end[slot]) == 0) e->gpu_ms = ms;
        e->timing_pending[slot] = false;
    }
    const float white_nits = f->white_nits > 0.0f ? f->white_nits : VD_DEFAULT_WHITE_NITS;
    // A discontinuity in motion data breaks the chain to the last full frame. Start a fresh network
    // pass even when the requested cadence would have reused the old delta this frame.
    const bool motion = motion_available(e, f);
    const bool depth = motion && depth_available(e, f);
    const bool reset = f->reset || motion != e->motion_active || (!f->delta_pitch && depth != e->depth_active);
    int mode = VD_SHARED_BYPASS;
    if (f->mode == VD_SHARED_FULL || (f->mode == VD_SHARED_REUSE && reset)) mode = VD_SHARED_FULL;
    else if (f->mode == VD_SHARED_REUSE && e->delta_valid) mode = VD_SHARED_REUSE;
    const bool full = mode == VD_SHARED_FULL;
    const bool trace = motion && !reset && e->history_valid && mode != VD_SHARED_BYPASS;
    int hp = e->plan->hp, wp = e->plan->wp;
    const size_t depth_bytes = size_t(hp) * size_t(wp) * sizeof(float);
    if (f->delta_pitch && (!full || !e->shared_ptr[3] || f->delta_pitch < size_t(wp) * 4 ||
                           size_t(hp) * f->delta_pitch > e->shared_bytes[3])) return fail("invalid shared delta surface");
    if (depth && !e->depth_planes && check(cu.cuMemAlloc_v2(&e->depth_planes, depth_bytes * 2), "cuMemAlloc (depth history)"))
        return -1;
    if (trace && e->motion_accumulating && !e->motion_spare &&
        check(cu.cuMemAlloc_v2(&e->motion_spare, size_t(hp) * size_t(wp) * 8), "cuMemAlloc (accumulated motion)"))
        return -1;
#ifdef VD_NR_LOOK
    if (full && prepare_look(e)) return -1;
#endif
    const int temporal = f->temporal == VD_TEMPORAL_MOTION && !motion ? VD_TEMPORAL_ZERO : f->temporal;
    const int prep = full ? begin_frame(e, temporal, reset) : 0;

    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wait{};
    wait.params.fence.value = f->wait_value;
    if (check(cu.cuWaitExternalSemaphoresAsync(&e->shared_fence, &wait, 1, e->stream), "cuWaitExternalSemaphoresAsync")) return -1;
    // From here on the fence must be signalled whatever happens, or the caller's queue would wait for ever.
    int status = 0;
    int timing = -1;
    if (full && !e->timing_pending[e->timing_next]) {   // else more frames are in flight than there are pairs: not timed
        timing = e->timing_next;
        e->timing_next = (e->timing_next + 1) % VdEngine::kTimingRing;
        status = check(cu.cuEventRecord(e->timing_start[timing], e->stream), "cuEventRecord");
    }
    CUdeviceptr offsets = 0;
    if (!status && (trace || (depth && full))) {
        CUdeviceptr raw = e->shared_ptr[2], previous = 0;
        if (trace && e->motion_accumulating) {
            // Only prep2 reads this plan buffer, outside the captured network graph.
            std::swap(e->motion_spare, e->buffers[size_t(e->buf_motion)]);
            previous = e->motion_spare;
        }
        if (trace) offsets = e->buffers[size_t(e->buf_motion)];
        int mw = f->motion_width, mh = f->motion_height, pitch = f->motion_pitch, format = f->motion_format;
        float sx = f->motion_scale_x, sy = f->motion_scale_y, bx = f->motion_bias_x, by = f->motion_bias_y;
        CUdeviceptr z = depth ? raw + f->depth_offset : 0;
        CUdeviceptr old_z = depth && trace && e->depth_active ? e->depth_planes + e->depth_index * depth_bytes : 0;
        CUdeviceptr new_z = depth ? e->depth_planes + (1 - e->depth_index) * depth_bytes : 0;
        int dw = f->depth_width, dh = f->depth_height, dp = f->depth_pitch, inverted = f->depth_inverted;
        float bias = f->depth_bias;
        CUdeviceptr write_offsets = offsets;
        void* arguments[] = {&raw, &mw, &mh, &pitch, &format, &sx, &sy, &bx, &by, &previous, &write_offsets, &hp, &wp,
                             &z, &dw, &dh, &dp, &inverted, &bias, &old_z, &new_z};
        const size_t pixels = size_t(hp) * size_t(wp);
        if (trace && depth && !old_z) {
            // The v1 depth kernel expects a valid preceding map whenever it
            // writes offsets. Trace motion separately on the first frame back,
            // then populate only new_z. Never compare against pre-gap depth.
            status = launch_flat(e, e->fn_motion, pixels, arguments, "cuLaunchKernel shared_motion");
            previous = write_offsets = 0;
            if (!status) status = launch_flat(e, e->fn_motion_depth, pixels, arguments, "cuLaunchKernel seed depth");
        } else {
            status = launch_flat(e, depth ? e->fn_motion_depth : e->fn_motion, pixels, arguments, "cuLaunchKernel shared_motion");
        }
    }
    CUdeviceptr source = e->shared_ptr[0];
    int width = f->width, height = f->height, pitch = f->pitch, format = f->format, transfer = f->transfer;
    float white = white_nits;
    if (full) {
        CUdeviceptr color = e->buffers[size_t(e->buf_input)];
        void* arguments[] = {&source, &color, &width, &height, &pitch, &format, &hp, &wp, &transfer, &white};
        if (!status) status = launch_flat(e, packed ? e->fn_shared_down_r11 : e->fn_shared_down,
                                          (unsigned long long)hp * (unsigned long long)wp, arguments, "cuLaunchKernel shared_down");
        if (!status) status = run_passes(e, prep, VD_OUT_DELTA10, prep == 2 ? offsets : 0);
        if (!status && f->delta_pitch) {
            // Standard plans all have D3D12-aligned rows. Keep custom widths valid, too.
            const size_t row = size_t(wp) * 4;
            const size_t rows = f->delta_pitch == row ? 1 : size_t(hp);
            const size_t bytes = rows == 1 ? row * hp : row;
            for (size_t y = 0; !status && y < rows; ++y)
                status = check(cu.cuMemcpyDtoDAsync_v2(e->shared_ptr[3] + y * f->delta_pitch,
                    e->buffers[size_t(e->buf_output)] + y * row, bytes, e->stream), "export NR delta");
        }
    }
    if (!status) {
        CUdeviceptr delta = e->buffers[size_t(e->buf_output)], result = e->shared_ptr[1];
        CUdeviceptr osd = e->osd_w > 0 ? e->osd_device : 0;
        int split = f->split_x;
        int osd_w = osd ? e->osd_w : 0, osd_h = osd ? e->osd_h : 0, osd_x = f->osd_x, osd_y = f->osd_y;
        int flags = mode == VD_SHARED_BYPASS ? 1 : 0;
        void* arguments[] = {&offsets, &source, &delta, &result, &width, &height, &pitch, &format, &hp, &wp, &split, &osd,
                             &osd_w, &osd_h, &osd_x, &osd_y, &flags, &transfer, &white};
        const bool reproject = trace && mode == VD_SHARED_REUSE;
        status = launch_flat(e, reproject ? e->fn_reproject : e->fn_shared_apply, size_t(width) * size_t(height),
                             reproject ? arguments : arguments + 1, reproject ? "cuLaunchKernel shared_reproject" : "cuLaunchKernel shared_apply");
    }
    if (!status && timing >= 0) {
        status = check(cu.cuEventRecord(e->timing_end[timing], e->stream), "cuEventRecord");
        if (!status) e->timing_pending[timing] = true;
    }
    const std::string failure = status ? g_error : std::string();
    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS signal{};
    signal.params.fence.value = f->signal_value;
    const int signalled = check(cu.cuSignalExternalSemaphoresAsync(&e->shared_fence, &signal, 1, e->stream), "cuSignalExternalSemaphoresAsync");
    cu.cuStreamQuery(e->stream);        // hand the batched launches to the GPU now
    if (status || signalled) {
        // The frame is incomplete. If the signal was queued the caller may still wait for it (and must then not
        // use the result); that is reported as 1, any other failure as -1.
        clear_shared_history(e);
        if (status) g_error = failure;
        return signalled ? -1 : 1;
    }
    if (mode == VD_SHARED_BYPASS) {
        clear_shared_history(e);
        return 0;
    }
    e->motion_active = motion;
    e->depth_active = depth;
    if (depth) e->depth_index = 1 - e->depth_index;
    e->motion_readable = trace;
    e->motion_accumulating = trace && !full;
    if (full) {
        e->history_valid = true;
        e->delta_valid = true;
        e->frame_index++;
    }
    return 0;
}

int vd_shared_set_osd(VdEngine* e, const void* pixels, int width, int height)
{
    if (!pixels || width <= 0 || height <= 0) {
        e->osd_w = e->osd_h = 0;
        return 0;
    }
    const size_t count = size_t(width) * size_t(height);
    if (count > size_t(VD_OSD_MAX_PIXELS)) return fail("the text bitmap is too large");
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    if (!e->osd_device) {
        CUdeviceptr device = 0;
        if (check(cu.cuMemAlloc_v2(&device, size_t(VD_OSD_MAX_PIXELS) * 4), "cuMemAlloc (text bitmap)")) return -1;
        for (void*& host : e->osd_host) {
            if (check(cu.cuMemAllocHost_v2(&host, size_t(VD_OSD_MAX_PIXELS) * 4), "cuMemAllocHost (text bitmap)")) {
                cu.cuMemFree_v2(device);
                return -1;
            }
        }
        e->osd_device = device;
    }
    // Two staging buffers in turn: the upload of the previous bitmap may still be queued behind a running frame.
    e->osd_slot ^= 1;
    std::memcpy(e->osd_host[e->osd_slot], pixels, count * 4);
    if (check(cu.cuMemcpyHtoDAsync_v2(e->osd_device, e->osd_host[e->osd_slot], count * 4, e->stream), "upload (text bitmap)")) {
        e->osd_w = e->osd_h = 0;
        return -1;
    }
    e->osd_w = width;
    e->osd_h = height;
    return 0;
}

int vd_debug_read(VdEngine* e, int what, void* destination, unsigned long long bytes)
{
    Scope scope(e);
    if (!scope.ok) return fail("cannot make the CUDA context current");
    if (check(cu.cuStreamSynchronize(e->stream), "cuStreamSynchronize")) return -1;
    CUdeviceptr source = 0;
    unsigned long long available = 0;
    if (what == 0 || what == 1) {
        source = e->shared_ptr[what];
        available = e->shared_bytes[what];
    } else if ((what == 2 || what == 3) && e->plan) {
        const int index = what == 2 ? e->buf_input : e->buf_output;
        source = e->buffers[size_t(index)];
        available = e->plan->buffers[size_t(index)].bytes;
    } else if (what == 4 && e->plan) {
        available = size_t(e->plan->hp) * size_t(e->plan->wp) * 8;
        if (!e->motion_readable && bytes <= available) {
            std::memset(destination, 0, size_t(bytes));
            return 0;
        }
        if (e->motion_readable) source = e->buffers[size_t(e->buf_motion)];
    }
    if (!source || bytes > available) return fail("nothing to read back, or the request is larger than the buffer");
    return check(cu.cuMemcpyDtoH_v2(destination, source, size_t(bytes)), "cuMemcpyDtoH");
}

}  // extern "C"
