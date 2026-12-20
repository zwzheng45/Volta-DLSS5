#include "nr_session.h"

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
    bridge_.shutdown();
    attached_ = false;
}

void NrSession::apply_params()
{
    if (!params_dirty_ || !engine_) return;
    params_dirty_ = false;
    vd_set_param(engine_, "intensity", settings_.intensity);
    vd_set_param(engine_, "tone", settings_.tone);
    vd_set_param(engine_, "structure", settings_.structure);
    vd_set_param(engine_, "style", float(settings_.style) / 128.0f);
    vd_set_param(engine_, "fixed_noise", settings_.fixed_noise ? 1.0f : 0.0f);
    if (applied_style_ != settings_.style) {        // the history was rendered in the other style
        applied_style_ = settings_.style;
        bridge_.request_reset();
    }
}

void NrSession::on_present(IDXGISwapChain3* swapchain, ID3D12Device* device, ID3D12CommandQueue* queue, bool hdr)
{
    if (!swapchain || !device || !queue) return;
    if (stopping_.load(std::memory_order_relaxed) || !engine_ready_.load(std::memory_order_acquire)) return;

    DXGI_SWAP_CHAIN_DESC1 desc{};
    if (FAILED(swapchain->GetDesc1(&desc)) || desc.Width < 320 || desc.Height < 180) return;
    const ULONGLONG now = GetTickCount64();

    Exclusive guard(lock_);
    if (standby_) {
        if (attached_) detach_locked();
        return;
    }

    // One swap chain is processed: the first one, a larger one, or another one once the current went quiet.
    if (active_ != swapchain) {
        const unsigned long long area_new = static_cast<unsigned long long>(desc.Width) * desc.Height;
        const unsigned long long area_old = static_cast<unsigned long long>(active_width_) * active_height_;
        if (active_ && now - active_tick_ <= 2000 && area_new <= area_old) return;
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
    status_.back_width = desc.Width;
    status_.back_height = desc.Height;
    status_.back_format = int(desc.Format);
    status_.hdr = hdr;

    presents_++;
    if (now - fps_tick_ >= 1000) {
        status_.fps = double(presents_ - fps_presents_) * 1000.0 / double(now - fps_tick_);
        fps_tick_ = now;
        fps_presents_ = presents_;
    }

    LUID luid{};
    device->GetAdapterLuid(&luid);
    if (std::memcmp(&luid, engine_luid_, 8) != 0) {
        fail_locked(NR_WRONG_ADAPTER, "the game renders on another GPU than " + status_.device +
                                          ": set it to High Performance in the Windows graphics settings");
        return;
    }
    if (hdr) {
        if (attached_) detach_locked();
        fail_locked(NR_UNSUPPORTED, "HDR output is not supported: switch HDR off in the game");
        return;
    }
    if (status_.state == NR_BRIDGE_FAILED) return;      // until retry() or another swap chain

    if (attached_ && !bridge_.ready()) {                // its watchdog gave up between two frames
        const std::string reason = last_bridge_message();
        attached_ = false;
        fail_locked(NR_BRIDGE_FAILED, reason.empty() ? kBridgeFailure : reason);
        return;
    }
    if (!attached_) {
        clear_bridge_message();
        if (!bridge_.init(engine_, device, queue, &NrSession::bridge_log)) {
            const std::string reason = last_bridge_message();
            fail_locked(NR_BRIDGE_FAILED, reason.empty() ? kBridgeFailure : reason);
            return;
        }
        attached_ = true;
        log(3, "attached to D3D12 swap chain %p (%ux%u, format %d)", static_cast<void*>(swapchain), desc.Width, desc.Height,
            int(desc.Format));
    }

    bridge_.set_max_height(settings_.max_height > 0 ? settings_.max_height : 1080);
    int choice = -1;
    for (size_t i = 0; i < bridge_.plans().size(); i++)
        if (bridge_.plans()[i].first == settings_.width && bridge_.plans()[i].second == settings_.height) choice = int(i);
    bridge_.set_plan_choice(choice);
    apply_params();

    if (!settings_.enabled || settings_.view == NR_VIEW_ORIGINAL) {
        status_.state = NR_ACTIVE;
        status_.message.clear();
        bridge_.request_reset();        // the history ends here
        return;
    }

    BridgeFrameOptions options{};
    options.temporal = settings_.temporal;
    options.split = settings_.view == NR_VIEW_SPLIT;
    options.mode = settings_.reuse > 0 && bridge_.frames() % static_cast<unsigned long long>(settings_.reuse + 1) != 0 ? VD_SHARED_REUSE
                                                                                                                  : VD_SHARED_FULL;

    ID3D12Resource* backbuffer = nullptr;
    if (FAILED(swapchain->GetBuffer(swapchain->GetCurrentBackBufferIndex(), __uuidof(ID3D12Resource), reinterpret_cast<void**>(&backbuffer))) ||
        !backbuffer)
        return;
    clear_bridge_message();
    const bool processed = bridge_.process(backbuffer, options);
    backbuffer->Release();

    if (!processed) {
        const std::string reason = last_bridge_message();
        if (bridge_.failed()) {
            attached_ = false;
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
    status_.frames = bridge_.frames();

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

void NrSession::on_swapchain_release(IDXGISwapChain3* swapchain, bool resize)
{
    Exclusive guard(lock_);
    if (active_ != swapchain) return;
    if (resize) {
        if (bridge_.ready()) bridge_.flush();       // its copies still reference the old buffers
        return;
    }
    detach_locked();
    active_ = nullptr;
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
    applied_style_ = -1;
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
    if (settings.reuse != settings_.reuse || settings.temporal != settings_.temporal) bridge_.request_reset();
    settings_ = settings;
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
