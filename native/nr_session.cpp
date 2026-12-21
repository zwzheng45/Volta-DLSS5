#include "nr_session.h"
#include "motion_feed.h"
#include "nr_scheduler.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace {

// The bridge reports through a plain function pointer; there is one session per process.
NrSession* g_log_session = nullptr;
SRWLOCK g_bridge_message_lock = SRWLOCK_INIT;
std::string g_bridge_message;

constexpr const char* kBridgeFailure = "DLSS 5 switched off after an error (see the log)";

struct Exclusive {
    SRWLOCK& lock;
    explicit Exclusive(SRWLOCK& l) : lock(l) { AcquireSRWLockExclusive(&lock); }
    ~Exclusive() { ReleaseSRWLockExclusive(&lock); }
};

struct Shared {
    SRWLOCK& lock;
    explicit Shared(SRWLOCK& l) : lock(l) { AcquireSRWLockShared(&lock); }
    ~Shared() { ReleaseSRWLockShared(&lock); }
};

std::string narrow(const std::wstring& text)
{
    if (text.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), int(text.size()), nullptr, 0, nullptr, nullptr);
    std::string out(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, text.c_str(), int(text.size()), out.data(), n, nullptr, nullptr);
    return out;
}

// The bridge explains a failure in its last line: forgotten before each call into it, read after one failed.
void clear_bridge_message()
{
    Exclusive guard(g_bridge_message_lock);
    g_bridge_message.clear();
}

std::string last_bridge_message()
{
    Shared guard(g_bridge_message_lock);
    return g_bridge_message;
}

}  // namespace

void NrSession::log(int level, const char* format, ...)
{
    if (!log_) return;
    char text[640];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    log_(level, text);
}

void NrSession::bridge_log(const char* message)
{
    {
        Exclusive guard(g_bridge_message_lock);
        g_bridge_message = message;
    }
    if (g_log_session) g_log_session->log(3, "bridge: %s", message);
}

bool NrSession::start_engine(const std::wstring& pack_path)
{
    Exclusive control(control_);
    if (started_.exchange(true)) return false;
    g_log_session = this;
    pack_path_ = pack_path;
    {
        Exclusive guard(lock_);
        status_.state = NR_LOADING;
        status_.message.clear();
    }
    loader_ = CreateThread(nullptr, 0, &NrSession::loader_entry, this, 0, nullptr);
    if (!loader_) {
        Exclusive guard(lock_);
        fail_locked(NR_ENGINE_FAILED, "could not start the loader thread");
    }
    return true;
}

unsigned long __stdcall NrSession::loader_entry(void* self)
{
    auto* s = static_cast<NrSession*>(self);
    const DWORD attributes = GetFileAttributesW(s->pack_path_.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY)) {
        Exclusive guard(s->lock_);
        s->fail_locked(NR_ENGINE_FAILED, "model pack not found: " + narrow(s->pack_path_));
        return 1;
    }
    const ULONGLONG t0 = GetTickCount64();
    VdEngine* engine = nullptr;
    if (vd_create(s->pack_path_.c_str(), -1, VD_SCHED_BLOCKING, &engine)) {
        const std::string error = vd_last_error();
        Exclusive guard(s->lock_);
        s->fail_locked(NR_ENGINE_FAILED, error);
        return 1;
    }
    vd_device_luid(engine, s->engine_luid_);
    s->log(3, "engine ready on %s in %llu ms (%d processing resolutions)", vd_device_name(engine), GetTickCount64() - t0,
           vd_plan_count(engine));
    {
        Exclusive guard(s->lock_);
        s->engine_ = engine;
        s->status_.device = vd_device_name(engine);
        s->status_.state = NR_WAITING;
        s->status_.message.clear();
        s->status_.plans.clear();
        for (int i = 0; i < vd_plan_count(engine); i++) {
            int w = 0, h = 0;
            vd_plan_size(engine, i, &w, &h);
            s->status_.plans.emplace_back(w, h);
        }
        s->params_dirty_ = true;
    }
    s->engine_ready_.store(true, std::memory_order_release);
    return 0;
}

void NrSession::fail_locked(NrState state, const std::string& message)
{
    const bool changed = status_.state != state || status_.message != message;
    status_.state = state;
    status_.message = message;
    if (changed) log(state == NR_WRONG_ADAPTER || state == NR_UNSUPPORTED ? 2 : 1, "%s", message.c_str());
}

void NrSession::detach_locked()
{
    NrScheduler::detach();
    motion_feed::listen(nullptr);
    status_.route = status_.backend = NR_AUTO;
    inputs_ = {};
    status_.active_route = status_.history_input = status_.history_backend = NR_AUTO;
    status_.observed_mw = status_.observed_mh = 0;
    status_.render_w = status_.render_h = status_.output_w = status_.output_h = 0;
    status_.frame_generation = -1;
    status_.stage = NR_BEFORE_FX;
    status_.paused = status_.scene_applied = status_.scene_depth = false;
    status_.delta_source = 0;
    status_.route_reason.clear();
    status_.motion = status_.depth = false;
    timing_tick_ = timing_count_ = 0;
    status_.display_ms = timing_sum_ = 0;
    bridge_.shutdown();
    bridge11_.shutdown();
    attached_ = false;
    attached_queue_ = nullptr;
}

static VdLook resolve_look(const NrSettings& s)
{
    const auto encode = [](const auto& pass) -> VdLookPass {
        return {float(pass.style) / 128.0f, pass.tone, pass.structure, float(pass.skin) / 100.0f};
    };
    VdLook look{s.passes, s.edit_strength, s.delta_passes, {}};
    look.passes[0] = encode(s);
    for (int i = 1; i < s.passes && i < VD_MAX_PASSES; ++i) {
        const NrPassSettings& pass = s.extra[i - 1];
        look.passes[i] = pass.follow ? look.passes[0] : encode(pass);
    }
    return look;
}

bool NrSession::apply_params()
{
    const VdLook look = resolve_look(settings_);
    if (vd_set_look(engine_, &look) || vd_set_param(engine_, "intensity", settings_.intensity) ||
        vd_set_param(engine_, "fixed_noise", settings_.fixed_noise ? 1.0f : 0.0f)) {
        fail_locked(NR_BRIDGE_FAILED, vd_last_error());
        return false;
    }
    params_dirty_ = false;
    return true;
}

// The reference white of an HDR picture: the user's, or 203 nits - except for scRGB on a display that is not in HDR
// mode, where the compositor shows 1.0 (80 nits by the book) as the display's white. The display is asked now and then.
float NrSession::white_for(IDXGISwapChain* swapchain, int transfer, unsigned long long now)
{
    if (settings_.hdr_white > 0.0f) return settings_.hdr_white;
    if (transfer != VD_TRANSFER_SCRGB) return VD_DEFAULT_WHITE_NITS;
    if (!display_tick_ || now - display_tick_ >= 2000) {
        display_tick_ = now;
        display_hdr_ = true;
        IDXGIOutput* output = nullptr;
        if (SUCCEEDED(swapchain->GetContainingOutput(&output)) && output) {
            IDXGIOutput6* output6 = nullptr;
            if (SUCCEEDED(output->QueryInterface(__uuidof(IDXGIOutput6), reinterpret_cast<void**>(&output6))) && output6) {
                DXGI_OUTPUT_DESC1 desc{};
                if (SUCCEEDED(output6->GetDesc1(&desc))) display_hdr_ = desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
                output6->Release();
            }
            output->Release();
        }
    }
    return display_hdr_ ? VD_DEFAULT_WHITE_NITS : 80.0f;
}

bool NrSession::on_present(const NrTarget& target, NrColorSpace space)
{
    IDXGISwapChain* swapchain = target.chain;
    if (!swapchain || (!target.device11 && !target.device12)) return false;
    if (stopping_.load(std::memory_order_relaxed) || !engine_ready_.load(std::memory_order_acquire)) return false;

    DXGI_SWAP_CHAIN_DESC chain_desc{};
    if (FAILED(swapchain->GetDesc(&chain_desc))) return false;
    const auto& desc = chain_desc.BufferDesc;
    if (desc.Width < 320 || desc.Height < 180) return false;
    const ULONGLONG now = GetTickCount64();

    Exclusive guard(lock_);
    if (standby_) {
        if (attached_) detach_locked();
        frame_pending_ = false;
        return false;
    }

    // One swap chain is processed: the first one, a larger one, or another one once the current went quiet.
    if (active_ != swapchain) {
        const unsigned long long area_new = static_cast<unsigned long long>(desc.Width) * desc.Height;
        const unsigned long long area_old = static_cast<unsigned long long>(active_width_) * active_height_;
        if (active_ && now - active_tick_ <= 2000 && area_new <= area_old) return false;
        detach_locked();
        active_ = swapchain;
        presents_ = 0;
        fps_tick_ = now;
        fps_presents_ = 0;
        status_.fps = 0.0;
        status_.state = NR_WAITING;
        status_.message.clear();
    }
    active_width_ = desc.Width;
    active_height_ = desc.Height;
    active_tick_ = now;
    status_.api = target.device11 ? 11 : 12;
    status_.back_width = desc.Width;
    status_.back_height = desc.Height;
    status_.back_format = int(desc.Format);
    // a float back buffer is scRGB: DXGI has no other colour space for it
    if (desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT && space == NR_COLOR_SDR) space = NR_COLOR_SCRGB;
    status_.color_space = space;
    frame_space_ = space;
    if (frame_pending_) {
        NrScheduler::detach();
        motion_feed::listen(nullptr);
        status_.motion = status_.depth = false;
        bridge_.request_reset();
    }
    frame_pending_ = false;

    presents_++;
    if (now - fps_tick_ >= 1000) {
        status_.fps = double(presents_ - fps_presents_) * 1000.0 / double(now - fps_tick_);
        fps_tick_ = now;
        fps_presents_ = presents_;
    }

    LUID luid{};
    if (!attached_ && target.device11) {
        Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC info{};
        if (FAILED(D3D11Bridge::adapter(target.device11, &adapter)) || FAILED(adapter->GetDesc(&info))) {
            fail_locked(NR_UNSUPPORTED, "cannot identify the game's D3D11 adapter");
            return false;
        }
        luid = info.AdapterLuid;
    } else if (!attached_) {
        target.device12->GetAdapterLuid(&luid);
    }
    if (!attached_ && std::memcmp(&luid, engine_luid_, 8) != 0) {
        fail_locked(NR_WRONG_ADAPTER, "the game renders on another GPU than " + status_.device +
                                          ": set it to High Performance in the Windows graphics settings");
        return false;
    }
    if (space == NR_COLOR_OTHER) {
        if (attached_) detach_locked();
        fail_locked(NR_UNSUPPORTED, "this HDR colour space is not supported (only HDR10 and scRGB are)");
        return false;
    }
    if (status_.state == NR_BRIDGE_FAILED) return false;    // until retry() or another swap chain

    if (attached_ && !bridge_.ready()) {                    // its watchdog gave up between two frames
        const std::string reason = last_bridge_message();
        detach_locked();
        fail_locked(NR_BRIDGE_FAILED, reason.empty() ? kBridgeFailure : reason);
        return false;
    }
    frame_pending_ = true;
    return true;
}

void NrSession::process(const NrTarget& target, D3D12_RESOURCE_STATES state)
{
    IDXGISwapChain* swapchain = target.chain;
    if (!swapchain || (!target.device11 && (!target.device12 || !target.queue12))) return;
    if (stopping_.load(std::memory_order_relaxed) || !engine_ready_.load(std::memory_order_acquire)) return;

    Exclusive guard(lock_);
    if (standby_ || active_ != swapchain || !frame_pending_) return;
    frame_pending_ = false;
    const ULONGLONG now = GetTickCount64();
    const NrColorSpace space = frame_space_;

    if (attached_ && attached_queue_ != target.queue12) detach_locked();     // the frames come through another queue now
    if (!attached_) {
        clear_bridge_message();
        if ((target.device11 && !bridge11_.init(target.device11, &NrSession::bridge_log)) ||
            !bridge_.init(engine_, target.device11 ? bridge11_.device() : target.device12,
                          target.device11 ? bridge11_.queue() : target.queue12, &NrSession::bridge_log)) {
            const std::string reason = last_bridge_message();
            detach_locked();
            fail_locked(NR_BRIDGE_FAILED, reason.empty() ? kBridgeFailure : reason);
            return;
        }
        attached_ = true;
        attached_queue_ = target.queue12;
        log(3, "attached to D3D%d swap chain %p (%ux%u, format %d)", status_.api, static_cast<void*>(swapchain), status_.back_width, status_.back_height,
            status_.back_format);
    }

    bridge_.set_max_height(settings_.max_height > 0 ? settings_.max_height : 1080);
    int choice = -1;
    for (size_t i = 0; i < bridge_.plans().size(); i++)
        if (bridge_.plans()[i].first == settings_.width && bridge_.plans()[i].second == settings_.height) choice = int(i);
    bridge_.set_plan_choice(choice);
    const bool settings_changed = params_dirty_;
    if (settings_changed && !apply_params()) return;
    status_.reset = false; // A skipped frame did not submit a history reset.
    status_.token = status_.delta_source = 0;
    status_.scene_depth = false;
#ifdef VOLTA_FRAME_TRACE
    status_.metrics = {};
    status_.raw_route = status_.raw_backend = NR_AUTO;
    status_.raw_reason.clear();
    status_.dispatch_flags = status_.submit_queue = 0;
    status_.motion_format = status_.color_format = status_.output_format = 0;
    status_.texture_w = status_.texture_h = status_.depth_format = 0;
#endif

    if (!settings_.enabled || settings_.view == NR_VIEW_ORIGINAL) {
        NrScheduler::suspend(now);
        motion_feed::listen(nullptr);
        status_.paused = status_.scene_applied = false;
        status_.stage = NR_BEFORE_FX;
        status_.bound_input = false;
        status_.route = status_.backend = NR_AUTO;
        inputs_ = {};
        status_.active_route = status_.history_input = status_.history_backend = NR_AUTO;
        status_.observed_mw = status_.observed_mh = 0;
        status_.render_w = status_.render_h = status_.output_w = status_.output_h = 0;
        status_.frame_generation = -1;
        status_.route_reason.clear();
        status_.motion = status_.depth = false;
        status_.state = NR_ACTIVE;
        status_.message.clear();
        bridge_.request_reset();        // the history ends here
        return;
    }

    BridgeFrameOptions options{};
    options.state = state;
    options.temporal = settings_.temporal;
    options.split = settings_.view == NR_VIEW_SPLIT;
    options.transfer = space == NR_COLOR_HDR10 ? VD_TRANSFER_PQ : space == NR_COLOR_SCRGB ? VD_TRANSFER_SCRGB : VD_TRANSFER_SDR;
    if (options.transfer != VD_TRANSFER_SDR) options.white_nits = white_for(swapchain, options.transfer, now);
    status_.white_nits = options.white_nits;
    // A slider change needs a new delta even in a reuse frame, but keeps the history.
    options.mode = !settings_changed && settings_.reuse > 0 &&
                   bridge_.frames() % static_cast<unsigned long long>(settings_.reuse + 1) != 0 ? VD_SHARED_REUSE : VD_SHARED_FULL;

    clear_bridge_message();
    bool processed;
    NrScheduler::configure(target.queue12, settings_.route, settings_.position, options.split,
                           settings_.temporal == VD_TEMPORAL_MOTION, vd_shared_supports_r11(engine_) != 0);
    const ScheduledFrame frame = NrScheduler::take(target.queue12);
    const bool locked = settings_.route >= NR_DLSS && settings_.route <= NR_XESS;
    const bool require_scene = settings_.position == NR_PRE || settings_.position == NR_POST;
    // Differentiate the game's input, the current recording, and the resources
    // actually used by NR. Invalid/missing dispatches are common on generated
    // frames. They must not alternate Present history or the panel's layout.
    inputs_.observe(now, frame.route, frame.backend, frame.token != 0, frame.scene_format,
                    frame.motion_width, frame.motion_height);
    status_.observed_mw = inputs_.motion_width;
    status_.observed_mh = inputs_.motion_height;
    status_.frame_generation = frame.frame_generation;
    if (frame.token || inputs_.route == NR_AUTO) {
        status_.bound_input = frame.bound_input;
        status_.render_w = frame.render_w;
        status_.render_h = frame.render_h;
        status_.output_w = frame.output_w;
        status_.output_h = frame.output_h;
    }
    const bool valid = frame.token && !frame.failed && !frame.ambiguous && settings_.route != NR_PRESENT &&
                       (!locked || frame.route == settings_.route);
    const bool call = inputs_.calls.update(frame.route, frame.backend, valid);
    const bool vectors = inputs_.vectors.update(frame.route, frame.backend, valid && frame.vectors.texture);
    const bool automatic = settings_.position == NR_AUTOPOS;
    const bool scene = inputs_.scenes.update(frame.route, frame.backend, valid && frame.scene &&
                       frame.stage == (automatic ? NR_POST : settings_.position));
    // An ambiguous or invalidated recording can already have written its projection.
    // Never apply a second correction at Present on such a frame.
    const bool unavailable = (locked && !call) ||
                             (require_scene && !scene) || (!scene && frame.applied);
    const int stage = scene ? frame.stage : settings_.position <= NR_MARKER ? settings_.position : NR_BEFORE_FX;
    const bool listen = target.device12 && settings_.route != NR_PRESENT &&
                        settings_.temporal == VD_TEMPORAL_MOTION && vd_shared_supports_motion(engine_);
    const bool consumes = !unavailable && vectors && listen;
    const int history_input = consumes ? frame.route : NR_AUTO;
    const int history_backend = consumes ? frame.backend : NR_AUTO;
    const bool changed = status_.history_input != history_input || status_.history_backend != history_backend ||
                         status_.stage != stage || (scene && (status_.route != frame.route || status_.backend != frame.backend));
    if (changed || status_.paused != unavailable) bridge_.request_reset();
    if (unavailable && (!status_.paused || changed || (frame.token && status_.route != frame.route)))
        log(2, "NR paused: requested route or stage unavailable (input %s)", NrScheduler::name(frame.route));
    if (scene && frame.applied && (!status_.scene_applied || changed))
        log(3, "NR scene active: %s upscale (%s), one-frame delta, depth rejection %s", stage == NR_PRE ? "before" : "after",
            NrScheduler::name(frame.backend), frame.depth_test ? "on" : "off");
    status_.route = inputs_.route;
    status_.backend = inputs_.backend;
    status_.active_route = unavailable ? NR_AUTO : scene ? frame.route : NR_PRESENT;
    status_.history_input = history_input;
    status_.history_backend = history_backend;
    status_.stage = stage;
    status_.scene_applied = scene && frame.applied;
    status_.scene_depth = status_.scene_applied && frame.depth_test;
    status_.delta_source = status_.scene_applied ? frame.delta_source : 0;
    status_.token = frame.token;
    status_.paused = unavailable;
    const bool packed_hdr = !vd_shared_supports_r11(engine_) && settings_.position >= NR_PRE &&
                            inputs_.scene_format == DXGI_FORMAT_R11G11B10_FLOAT &&
                            (!locked || frame.route == settings_.route || inputs_.route == settings_.route);
    if (!scene && frame.applied) status_.route_reason = "projected";
    else if (packed_hdr) status_.route_reason = "r11g11b10";
    else if (unavailable) status_.route_reason = "locked";
    else if (scene) status_.route_reason = frame.applied ? "scene" : "seed";
    else if (!automatic || !call) status_.route_reason = "present";
    else if (!vectors) status_.route_reason = "no_motion";
    else if (!frame.vectors.depth) status_.route_reason = "no_depth";
    else if (frame.scene) status_.route_reason = "warming";
    else if (frame.vectors.motion.reset) status_.route_reason = "reset";
    else status_.route_reason = "no_scene";
#ifdef VOLTA_FRAME_TRACE
    status_.metrics = frame.metrics;
    status_.raw_route = frame.route;
    status_.raw_backend = frame.backend;
    status_.dispatch_flags = frame.dispatch_flags;
    status_.submit_queue = frame.submit_queue;
    status_.motion_format = frame.motion_format;
    status_.color_format = frame.color_format;
    status_.output_format = frame.output_format;
    status_.texture_w = frame.texture_w;
    status_.texture_h = frame.texture_h;
    status_.depth_format = frame.depth_format;
    status_.raw_reason = frame.ambiguous ? "multiple" : frame.failed ? "invalid" :
        unavailable ? "locked" : scene && !frame.applied ? "seed" :
        !scene && settings_.position == NR_AUTOPOS && settings_.route != NR_PRESENT ?
        (frame.token ? "incompatible" : "missing") : "";
#endif
    if (unavailable) {
        NrScheduler::finish(frame, nullptr);
        motion_feed::listen(nullptr);
        status_.motion = status_.depth = false;
        status_.state = NR_ACTIVE;
        return;
    }
    if (target.device11) {
        processed = bridge11_.process(swapchain, bridge_, options);
    } else {
        auto* chain12 = static_cast<IDXGISwapChain3*>(swapchain);
        Microsoft::WRL::ComPtr<ID3D12Resource> backbuffer;
        motion_feed::listen(listen ? target.queue12 : nullptr);
        const MotionSnapshot snapshot = motion_feed::take(target.queue12);
        if (scene) {
            backbuffer = frame.scene;
            options.state = D3D12_RESOURCE_STATE_COMMON;
            options.transfer = frame.linear ? VD_TRANSFER_SCENE : VD_TRANSFER_SDR;
            options.white_nits = frame.linear ? 80.0f * frame.exposure : 0.0f;
            options.mode = VD_SHARED_FULL;
            options.export_delta = true;
            options.split = false; // split-screen is applied to next frame's projected delta
            if (frame.vectors.motion.reset) bridge_.request_reset();
        } else if (FAILED(chain12->GetBuffer(chain12->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&backbuffer)))) {
            NrScheduler::finish(frame, nullptr);
            bridge_.request_reset();
            return;
        }
        if (listen && vectors) {
            options.motion = frame.vectors.motion;
            // A candidate with no published scene delta has a synthetic reset for the projection.
            // Keep the independent Present history while confirming continuity. A one-off
            // producer reset on an already active stream is handled by the scene path above.
            if (automatic && frame.scene && !scene) options.motion.reset = false;
        } else if (listen && !frame.token) options.motion = snapshot.motion;
        processed = bridge_.process(backbuffer.Get(), options);
        if (processed && status_.motion != bridge_.motion_active()) {
            status_.motion = bridge_.motion_active();
            if (status_.motion) log(3, "D3D12 motion vectors active (%ux%u)", options.motion.width, options.motion.height);
            else log(3, "no motion vectors this frame: using zero motion");
        }
        if (processed && status_.depth != bridge_.depth_active()) {
            status_.depth = bridge_.depth_active();
            if (status_.depth) log(3, "D3D12 depth rejection active (%ux%u)", options.motion.depth_width, options.motion.depth_height);
            else log(3, "D3D12 depth rejection inactive");
        }
    }

    NrScheduler::finish(frame, scene && processed ? bridge_.delta() : nullptr);
    if (!processed) {
        bridge_.request_reset();
        const std::string reason = last_bridge_message();
        if (bridge_.failed() || bridge11_.failed()) {
            detach_locked();
            fail_locked(NR_BRIDGE_FAILED, reason.empty() ? kBridgeFailure : reason);
        } else if (!reason.empty() || status_.state != NR_UNSUPPORTED) {    // the bridge names the reason once
            fail_locked(NR_UNSUPPORTED, reason.empty() ? "this back buffer cannot be processed" : reason);
        }
        return;
    }
    status_.state = NR_ACTIVE;
    status_.message.clear();
    status_.work_width = bridge_.work_width();
    status_.work_height = bridge_.work_height();
    status_.gpu_ms = bridge_.gpu_ms();
    if (status_.gpu_ms > 0) {
        timing_sum_ += status_.gpu_ms;
        ++timing_count_;
        if (now - timing_tick_ >= 500 || !status_.display_ms) {
            status_.display_ms = timing_sum_ / timing_count_;
            timing_tick_ = now;
            timing_sum_ = 0;
            timing_count_ = 0;
        }
    }
    status_.frames = bridge_.frames();
    status_.reset = bridge_.last_reset();
    status_.mode = bridge_.last_mode();

    const unsigned long long index = bridge_.frames() - 1;
    if (auto_dump_frame_ >= 0 && index == static_cast<unsigned long long>(auto_dump_frame_)) {
        auto_dump_frame_ = -1;
        if (bridge_.dump(auto_dump_dir_)) log(3, "auto diagnostic dump written to %s (frame %llu)", narrow(auto_dump_dir_).c_str(), index);
    }
    if (dump_requested_) {
        dump_requested_ = false;
        CreateDirectoryW(dump_dir_.c_str(), nullptr);
        wchar_t name[32];
        std::swprintf(name, 32, L"\\frame%03ld", dumps_.load());
        const std::wstring directory = dump_dir_ + name;
        if (bridge_.dump(directory)) {
            dumps_++;
            log(3, "diagnostic dump written to %s", narrow(directory).c_str());
        }
    }
}

void NrSession::on_swapchain_release(IDXGISwapChain* swapchain, bool resize)
{
    Exclusive guard(lock_);
    if (active_ != swapchain) return;
    if (resize) {
        inputs_ = {};
        bridge_.request_reset();
        frame_pending_ = false;
        NrScheduler::detach();
        motion_feed::listen(nullptr);
        status_.motion = status_.depth = false;
        if (bridge_.ready()) bridge_.flush();       // its copies still reference the old buffers
        return;
    }
    detach_locked();
    active_ = nullptr;
    frame_pending_ = false;
    active_width_ = active_height_ = 0;
    status_.back_width = status_.back_height = 0;
    status_.work_width = status_.work_height = 0;
    if (engine_) {
        status_.state = NR_WAITING;
        status_.message.clear();
    }
}

void NrSession::shutdown()
{
    Exclusive control(control_);
    stopping_ = true;
    if (loader_) {
        WaitForSingleObject(loader_, INFINITE);
        CloseHandle(loader_);
        loader_ = nullptr;
    }
    Exclusive guard(lock_);
    detach_locked();
    active_ = nullptr;
    active_width_ = active_height_ = 0;
    engine_ready_ = false;
    if (engine_) {
        vd_destroy(engine_);
        engine_ = nullptr;
    }
    status_ = NrStatus{};
    params_dirty_ = true;
    started_ = false;
    stopping_ = false;
    if (g_log_session == this) g_log_session = nullptr;
}

void NrSession::set_standby(const char* reason)
{
    Exclusive guard(lock_);
    const bool on = reason && *reason;
    if (on == standby_ && (!on || standby_reason_ == reason)) return;
    standby_ = on;
    standby_reason_ = on ? reason : "";
    if (on) log(2, "standing by: %s", reason);
    else log(3, "no longer standing by");
}

void NrSession::retry(const std::wstring& pack_path)
{
    NrState state;
    {
        Shared guard(lock_);
        state = status_.state;
    }
    if (state == NR_ENGINE_FAILED) {
        {
            Exclusive control(control_);
            if (loader_) {
                WaitForSingleObject(loader_, INFINITE);     // it has reported the failure and is on its way out
                CloseHandle(loader_);
                loader_ = nullptr;
            }
            started_ = false;
        }
        start_engine(pack_path);
    } else if (state == NR_BRIDGE_FAILED) {
        Exclusive guard(lock_);
        if (status_.state != NR_BRIDGE_FAILED) return;
        status_.state = NR_WAITING;      // the next frame sets the bridge up again
        status_.message.clear();
        log(3, "attaching again");
    }
}

NrSettings NrSession::settings() const
{
    Shared guard(lock_);
    return settings_;
}

void NrSession::set_settings(const NrSettings& settings)
{
    Exclusive guard(lock_);
    if (settings.enabled != settings_.enabled || settings.view != settings_.view)
        inputs_ = {};
    else if (settings.route != settings_.route)
        inputs_.select(settings.route);
    else if (settings.position != settings_.position)
        inputs_.scenes = {};
    const VdLook before = resolve_look(settings_), after = resolve_look(settings);
    bool reset_look = before.count != after.count;
    for (int i = 0; i < after.count && i < VD_MAX_PASSES; ++i)
        reset_look |= before.passes[i].style != after.passes[i].style;
    if (settings.reuse != settings_.reuse || settings.temporal != settings_.temporal || settings.fixed_noise != settings_.fixed_noise ||
        settings.position != settings_.position || settings.route != settings_.route ||
        settings.width != settings_.width || settings.height != settings_.height || reset_look ||
        settings.enabled != settings_.enabled || settings.view != settings_.view) {
        bridge_.request_reset();
        NrScheduler::invalidate();
    }
    settings_ = settings;
    if (attached_) NrScheduler::configure(settings.enabled && settings.view != NR_VIEW_ORIGINAL ? attached_queue_ : nullptr,
                                         settings.route, settings.position, settings.view == NR_VIEW_SPLIT,
                                         settings.temporal == VD_TEMPORAL_MOTION, vd_shared_supports_r11(engine_) != 0);
    params_dirty_ = true;
}

NrStatus NrSession::status() const
{
    Shared guard(lock_);
    NrStatus status = status_;
    if (standby_) {
        status.state = NR_STANDBY;
        status.message = standby_reason_;
    }
    return status;
}

bool NrSession::using_present() const
{
    Shared guard(lock_);
    return !status_.paused && status_.stage < NR_PRE;
}

void NrSession::request_dump(const std::wstring& directory)
{
    Exclusive guard(lock_);
    dump_dir_ = directory;
    dump_requested_ = true;
}

void NrSession::set_auto_dump(const std::wstring& directory, int frame)
{
    Exclusive guard(lock_);
    auto_dump_dir_ = directory;
    auto_dump_frame_ = frame;
}
