// ReShade add-on for Volta DLSS 5 (volta-dlss5.addon64).
//
// Loaded by ReShade (the build with full add-on support) next to the game. The settings are a tab of ReShade's
// overlay ("Volta DLSS 5") and live in ReShade.ini, section [VOLTA-DLSS5].
//
// D3D12 upscaler adapters can also submit a private scene for next-frame delta
// projection. NrSession consumes that scene instead of processing the back buffer.
// Where the Present pass runs among the ReShade effects is the user's choice:
//   before them   in the `present` event, which ReShade fires before it renders anything: the effects are applied
//                 on top of the processed picture
//   after them    in `reshade_finish_effects`: DLSS 5 works on the picture with the effects in it (ReShade's own
//                 overlay comes later still)
//   in between    after the technique VoltaDLSS5 (VoltaDLSS5.fx, which draws nothing) was rendered: its place in
//                 ReShade's list of effects is the place of the pass
// A frame in which the awaited event does not come (the effects are switched off, the technique is not in the
// list) is processed in `present` like the first case; see the frame bookkeeping below.
//
// Hotkeys (Ctrl+Alt+..., while the game is the foreground window): F10 on/off, F11 split-screen compare,
// F7 statistics, F6 diagnostic dump.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include "hook_ipc.h"
#include "nr_session.h"
#include "motion_feed.h"
#include "nr_scheduler.h"
#include "dlss_output.h"
#include "reshade_shim.h"
#ifdef VOLTA_FRAME_TRACE
#include "frame_probe.h"
#include "gpu_resource_trace.h"
#include <share.h>
#include <mutex>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" __declspec(dllexport) const char* NAME = "Volta DLSS 5";
extern "C" __declspec(dllexport) const char* DESCRIPTION =
    "DLSS 5 neural rendering on NVIDIA Volta (Tesla V100, Titan V), before, after or between the ReShade effects. "
    "Direct3D 11 and 12 with SDR, HDR10 and scRGB.";

extern "C" BOOLEAN NTAPI RtlDllShutdownInProgress(void);

namespace {

constexpr const char* kSection = "VOLTA-DLSS5";
constexpr const char* kPanelTitle = "Volta DLSS 5";
constexpr const char* kHookReason = "voltanr_hook.dll (dlss5.exe) is in charge of this game";

NrSession& g_session = *new NrSession;      // never destroyed: no D3D or CUDA calls from static destructors
HMODULE g_reshade_module = nullptr;
bool g_registered = false;                  // with ReShade; DllMain looks at it
std::wstring g_addon_dir;
std::wstring g_pack_path;
bool g_pack_missing = false;                // there was no pack to load when the engine was started
std::wstring g_dump_dir;
bool g_show_stats = false;
bool g_stats_event = false;                 // the reshade_overlay event is registered
bool g_chinese = false;
ULONGLONG g_language_tick = 0;
int g_other_api = 0;                        // an unsupported swap chain API

// Where the pass runs among the ReShade effects.
enum Position { kBeforeEffects = 0, kAfterEffects = 1, kAtMarker = 2 };
enum Place { kPlaceNone = 0, kPlacePresent, kPlaceEffects, kPlaceMarker, kPlaceEnd };
constexpr const char* kMarkerTechnique = "VoltaDLSS5";      // of VoltaDLSS5.fx
int g_position = NR_AUTOPOS;
int g_start_output = -1, g_next_output = -1;
bool g_output_failed = false;

// What is known of the frame a swap chain is presenting. ReShade's events for one swap chain come in order -
// present, reshade_begin_effects, reshade_render_technique for each technique, reshade_finish_effects (these three
// only if effects are rendered), reshade_present - and `present` cannot tell what will follow. So the frame before
// decides: if it had the event the pass is to run at, this one waits for it, and is processed in reshade_present
// should the event not come after all; otherwise it is processed in `present`. The picture is thus processed in
// every frame, and in the wrong place for one frame at most when effects are switched on or off.
struct ChainFrame {
    uint64_t swapchain = 0;         // ReShade's handle of the swap chain; 0: unused
    bool open = false;              // between present and reshade_present
    bool wanted = false;            // the session wants this frame processed
    bool processed = false;
    bool effects = false, marker = false;       // ReShade rendered effects / the marker technique in this frame
    int place = kPlaceNone;         // where the last frame was processed
    ULONGLONG tick = 0;
};
ChainFrame g_frames[4];
SRWLOCK g_frames_lock = SRWLOCK_INIT;
int g_logged_position = -1, g_logged_place = kPlaceNone;    // what the log was last told about the place of the pass
int g_place_lines = 0;

#ifdef VOLTA_FRAME_TRACE
// Diagnostic target only. Bounded CSV, no image data. Group events by chain and
// serial rather than thread (the game may present from a different worker each frame).
struct FrameTrace {
    std::mutex mutex;
    unsigned limit = 0;
    std::atomic<unsigned> serial{0};
    bool sweep = false;
    int toggles = 0;
    unsigned compare = 0;
    bool pixels = false;
    FILE* events = nullptr;
    FILE* samples = nullptr;
    struct Chain { uint64_t handle = 0; unsigned id = 0; } chains[8];
    void close() {
        if (events) std::fclose(events);
        if (samples) std::fclose(samples);
        events = samples = nullptr;
    }
    void event(const char* tag, uint64_t handle, ID3D12CommandQueue* queue = nullptr, int place = 0, int flags = 0)
    {
        if (!limit) return;
        std::lock_guard guard(mutex);
        const bool start = *tag == 'P', end = *tag == 'E';
        if (start && ++serial > limit) {
            if (serial == limit + 1) { close(); frame_probe::reset(); }
            return;
        }
        if (!serial || serial > limit) return;
        if (!events) {
            CreateDirectoryW(g_dump_dir.c_str(), nullptr);
            events = _wfsopen((g_dump_dir + L"\\present.csv").c_str(), L"wb", _SH_DENYNO);
            if (!events) { limit = 0; return; }
            std::fprintf(events, "id,event,ticks,thread,chain,queue,dxgi,index,flags,place,state,enabled,view,route,position,input,backend,stage,reason,token,applied,paused,motion,depth,reset,mode,processed,width,height,format,space,white,gpu_ms,fps,show_stats,temporal,fixed,reported_input,reported_backend,reported_reason,active_route,history_input,dispatch_flags,submit_queue,mv_format,color_format,output_format,observed_mw,observed_mh,ffx_generation,render_w,render_h,output_w,output_h,texture_w,texture_h,depth_format,scene_depth,delta_source,delta_age,measured_token,scene_samples,scene_rejected,scene_gpu_ms\n");
            if (pixels) samples = _wfsopen((g_dump_dir + L"\\pixels.csv").c_str(), L"wb", _SH_DENYNO);
            if (samples) std::fprintf(samples, "id,phase,ui_mean,ui_change,ui_lag2,scene_mean,scene_change,scene_lag2,ui_bright\n");
        }
        auto* slot = &chains[0];
        for (auto& c : chains) {
            if (c.handle == handle) { slot = &c; break; }
            if (c.id < slot->id) slot = &c;
        }
        if (start) *slot = {handle, serial.load()};
        const unsigned id = handle == slot->handle ? slot->id : 0;
        auto* chain = reinterpret_cast<IDXGISwapChain*>(handle);
        UINT presented = ~0u, index = ~0u;
        if (start && chain) {
            chain->GetLastPresentCount(&presented);
            if (queue) index = static_cast<IDXGISwapChain3*>(chain)->GetCurrentBackBufferIndex();
        }
        const auto st = g_session.status();
        const auto s = g_session.settings();
        LARGE_INTEGER ticks{};
        QueryPerformanceCounter(&ticks);
        std::fprintf(events, "%u,%s,%lld,%lu,%llx,%p,%u,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%llu,%d,%d,%d,%d,%d,%d,%llu,%u,%u,%d,%d,%.2f,%.3f,%.2f,%d,%d,%d,%d,%d,%s,%d,%d,%u,%p,%u,%u,%u,%u,%u,%d,%u,%u,%u,%u,%u,%u,%u,%d,%llu,%llu,%llu,%u,%u,%.4f\n",
            id,tag,ticks.QuadPart,GetCurrentThreadId(),handle,static_cast<void*>(queue),presented,index,flags,place,
            int(st.state),int(s.enabled),s.view,s.route,s.position,st.raw_route,st.raw_backend,st.stage,st.raw_reason.c_str(),st.token,
            int(st.scene_applied),int(st.paused),int(st.motion),int(st.depth),int(st.reset),st.mode,st.frames,st.back_width,
            st.back_height,st.back_format,st.color_space,st.white_nits,st.gpu_ms,st.fps,int(g_show_stats),s.temporal,int(s.fixed_noise),
            st.route,st.backend,st.route_reason.c_str(),st.active_route,st.history_input,st.dispatch_flags,
            reinterpret_cast<void*>(st.submit_queue),st.motion_format,st.color_format,st.output_format,
            st.observed_mw,st.observed_mh,st.frame_generation,st.render_w,st.render_h,st.output_w,st.output_h,
            st.texture_w,st.texture_h,st.depth_format,int(st.scene_depth),st.delta_source,
            st.delta_source ? st.token - st.delta_source : 0ull,st.metrics.token,st.metrics.samples,
            st.metrics.rejected,st.metrics.gpu_ms);
        if (samples && queue && id && (start || end)) {
            frame_probe::Sample p{};
            if (frame_probe::sample(chain, queue, id, end ? 1 : 0, p))
                std::fprintf(samples, "%llu,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%u\n",p.id,p.phase,p.ui_mean,p.ui_change,
                             p.ui_lag2,p.scene_mean,p.scene_change,p.scene_lag2,p.ui_bright);
        }
        if (end && id % 32 == 0) { std::fflush(events); if (samples) std::fflush(samples); }
    }
};
FrameTrace& trace = *new FrameTrace;
#endif

bool g_conflict = false;                    // voltanr_hook.dll is at work in this process
ULONGLONG g_conflict_tick = 0;

// ------------------------------------------------------------------------------------------------- helpers

std::wstring widen(const char* text)
{
    const int n = MultiByteToWideChar(CP_UTF8, 0, text, -1, nullptr, 0);
    std::wstring out(size_t(n > 1 ? n - 1 : 0), L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, text, -1, out.data(), n);
    return out;
}

std::string narrow(const std::wstring& text)
{
    const int n = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), int(text.size()), nullptr, 0, nullptr, nullptr);
    std::string out(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, text.c_str(), int(text.size()), out.data(), n, nullptr, nullptr);
    return out;
}

bool file_exists(const std::wstring& path)
{
    const DWORD attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

// Exists, and nobody is still writing it (a copy in progress).
bool file_ready(const std::wstring& path)
{
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    CloseHandle(file);
    return true;
}

bool is_absolute(const std::wstring& path)
{
    return path.size() >= 2 && (path[1] == L':' || (path[0] == L'\\' && path[1] == L'\\'));
}

void session_log(int level, const char* message)
{
    reshade::log::message(static_cast<reshade::log::level>(level), message);
}

// English or Simplified Chinese, following the language of ReShade's own overlay (which then has the glyphs).
const char* tr(const char* english, const char* chinese) { return g_chinese ? chinese : english; }

// ------------------------------------------------------------------------------------------------- config

// ReShade splits a value at its commas and hands the parts over with a zero after each: put the commas back.
bool config_string(const char* section, const char* key, std::string& value)
{
    char buffer[1024] = {};
    size_t size = sizeof(buffer) - 1;
    if (!reshade::get_config_value(nullptr, section, key, buffer, &size) || size == 0 || size >= sizeof(buffer)) return false;
    for (size_t i = 0; i + 1 < size; i++)
        if (buffer[i] == '\0') buffer[i] = ',';
    value = buffer;
    return true;
}

int config_int(const char* key, int fallback)
{
    std::string text;
    if (!config_string(kSection, key, text) || text.empty()) return fallback;
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    return *end ? fallback : int(value);
}

// Numbers are read and written without the C runtime: a game may have switched its locale to a decimal comma,
// which ReShade.ini would take for a separator.
float config_float(const char* key, float fallback)
{
    std::string text;
    if (!config_string(kSection, key, text) || text.empty()) return fallback;
    const char* p = text.c_str();
    const bool negative = *p == '-';
    if (*p == '-' || *p == '+') p++;
    if (*p < '0' || *p > '9') return fallback;
    double value = 0.0;
    for (; *p >= '0' && *p <= '9'; p++) value = value * 10.0 + (*p - '0');
    if (*p == '.' || *p == ',') {
        double scale = 0.1;
        for (p++; *p >= '0' && *p <= '9'; p++, scale *= 0.1) value += (*p - '0') * scale;
    }
    return float(negative ? -value : value);
}

void save_int(const char* key, int value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%d", value);
    reshade::set_config_value(nullptr, kSection, key, static_cast<const char*>(text));
}

void save_float(const char* key, float value)       // 0 <= value < 1000
{
    const int thousandths = int(double(value) * 1000.0 + 0.5);
    char text[32];
    std::snprintf(text, sizeof(text), "%d.%03d", thousandths / 1000, thousandths % 1000);
    reshade::set_config_value(nullptr, kSection, key, static_cast<const char*>(text));
}

struct PassKeys {
    const char *follow, *customized, *style, *tone, *structure, *skin;
};
constexpr PassKeys kPassKeys[] = {
    {"Pass2FollowPass1", "Pass2Customized", "Pass2Style", "Pass2Tone", "Pass2Structure", "Pass2Skin"},
    {"Pass3FollowPass1", "Pass3Customized", "Pass3Style", "Pass3Tone", "Pass3Structure", "Pass3Skin"},
    {"Pass4FollowPass1", "Pass4Customized", "Pass4Style", "Pass4Tone", "Pass4Structure", "Pass4Skin"},
};

void sanitize_look(int& style, float& tone, float& structure, int& skin)
{
    if (style < 0 || style > 2) style = 0;
    tone = std::clamp(tone, 0.0f, 1.0f);
    structure = std::clamp(structure, 0.0f, 1.0f);
    skin = std::clamp(skin, 0, 100);
}

// The range of the HDR white setting, in nits (what games offer as "paper white").
constexpr float kWhiteMin = 80.0f, kWhiteMax = 500.0f;

NrSettings sanitized(NrSettings s)
{
    s.view = s.view < 0 || s.view > NR_VIEW_SPLIT ? NR_VIEW_RESULT : s.view;
    if (s.route < NR_AUTO || s.route > NR_PRESENT) s.route = NR_AUTO;
    if (s.position < 0 || s.position > NR_AUTOPOS) s.position = NR_AUTOPOS;
    if (s.route == NR_PRESENT && s.position > NR_MARKER) s.position = NR_BEFORE_FX;
    s.intensity = std::clamp(s.intensity, 0.0f, 1.0f);
    s.passes = std::clamp(s.passes, 1, 4);
    s.edit_strength = std::clamp(s.edit_strength, 0.0f, 2.0f);
    s.delta_passes = std::clamp(s.delta_passes, 0.0f, 3.0f);
    sanitize_look(s.style, s.tone, s.structure, s.skin);
    for (auto& p : s.extra)
        sanitize_look(p.style, p.tone, p.structure, p.skin);
    s.reuse = s.reuse < 0 || s.reuse > 2 ? 0 : s.reuse;
    if (s.temporal < VD_TEMPORAL_OFF || s.temporal > VD_TEMPORAL_MOTION) s.temporal = VD_TEMPORAL_MOTION;
    if (s.width <= 0 || s.height <= 0) s.width = s.height = 0;
    s.hdr_white = s.hdr_white > 0.0f ? (s.hdr_white < kWhiteMin ? kWhiteMin : (s.hdr_white > kWhiteMax ? kWhiteMax : s.hdr_white)) : 0.0f;
    return s;
}

// The model pack: PackPath (relative to the add-on), next to the add-on, or the place shared between games.
// The first of these that exists; if none does, the first one named, for the message.
std::wstring find_pack()
{
    std::wstring configured;
    std::string text;
    if (config_string(kSection, "PackPath", text) && !text.empty()) {
        const std::wstring path = widen(text.c_str());
        configured = is_absolute(path) ? path : g_addon_dir + L"\\" + path;
        if (file_exists(configured)) return configured;
    }
    const std::wstring beside = g_addon_dir + L"\\vdlss_small.pack";
    if (file_exists(beside)) return beside;
    wchar_t local[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const std::wstring shared = std::wstring(local) + L"\\Volta-DLSS5\\vdlss_small.pack";
        if (file_exists(shared)) return shared;
    }
    return configured.empty() ? beside : configured;
}

// Chinese only where ReShade itself picks a font with Simplified Chinese glyphs.
void detect_language()
{
    std::string language;
    if (!config_string(kSection, "Language", language) || language.empty()) {
        if (!config_string("OVERLAY", "Language", language) || language.empty()) {
            ULONG count = 0, size = 0;      // what ReShade falls back to
            if (GetThreadPreferredUILanguages(MUI_LANGUAGE_NAME | MUI_UI_FALLBACK, &count, nullptr, &size) && size > 1) {
                std::wstring names(size, L'\0');
                if (GetThreadPreferredUILanguages(MUI_LANGUAGE_NAME | MUI_UI_FALLBACK, &count, names.data(), &size) && count > 0)
                    language = narrow(names.c_str());
            }
        }
    }
    g_chinese = language.compare(0, 2, "zh") == 0 && language.find("HK") == std::string::npos && language.find("TW") == std::string::npos &&
                language.find("Hant") == std::string::npos;
}

void refresh_language()
{
    const ULONGLONG tick = GetTickCount64();
    if (tick - g_language_tick < 1000) return;
    g_language_tick = tick;
    detect_language();
}

#ifdef VOLTA_FRAME_TRACE
// Configure only subsequently created devices in this process. Recording every
// draw can change the ordering of Present and the game's upscale submissions.
bool enable_page_faults()
{
    wchar_t system[MAX_PATH]{};
    const UINT n = GetSystemDirectoryW(system, MAX_PATH);
    if (!n || n >= MAX_PATH) return false;
    const auto d3d = GetModuleHandleW((std::wstring(system) + L"\\d3d12.dll").c_str());
    if (!d3d) return false;
    using GetDebugInterface = HRESULT (WINAPI*)(REFIID, void**);
    const auto get = reinterpret_cast<GetDebugInterface>(GetProcAddress(d3d, "D3D12GetDebugInterface"));
    Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred;
    if (!get || FAILED(get(IID_PPV_ARGS(&dred))) || !dred) return false;
    dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_OFF);
    dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
    return true;
}
#endif

void load_config()
{
    NrSettings s;
    s.enabled = config_int("Enabled", 1) != 0;
    s.view = config_int("View", NR_VIEW_RESULT);
    s.intensity = config_float("Intensity", 1.0f);
    s.tone = config_float("Tone", 1.0f);
    s.structure = config_float("Structure", 1.0f);
    s.style = config_int("Style", 0);
    s.skin = config_int("Skin", s.skin);
    s.passes = config_int("Passes", s.passes);
    s.edit_strength = config_float("EditStrength", s.edit_strength);
    s.delta_passes = config_float("DeltaPasses", s.delta_passes);
    for (int i = 0; i < 3; ++i) {
        const PassKeys& keys = kPassKeys[i];
        NrPassSettings& p = s.extra[i];
        p.follow = config_int(keys.follow, 1) != 0;
        p.customized = !p.follow || config_int(keys.customized, 0) != 0;
        p.style = config_int(keys.style, s.style);
        p.tone = config_float(keys.tone, s.tone);
        p.structure = config_float(keys.structure, s.structure);
        p.skin = config_int(keys.skin, s.skin);
    }
    s.width = config_int("Width", 0);
    s.height = config_int("Height", 0);
    s.max_height = config_int("MaxHeight", 1080);
    s.reuse = config_int("Reuse", 0);
    s.temporal = config_int("Temporal", VD_TEMPORAL_MOTION);
    s.fixed_noise = config_int("FixedNoise", 0) != 0;
    s.hdr_white = config_float("HdrWhite", 0.0f);
    // Backend-only callbacks cannot identify the game's input by themselves.
    // Bind them only under an explicit, exclusive OptiScaler input profile.
    const auto opti = g_addon_dir + L"\\OptiScaler.ini";
    auto input_is = [&](const wchar_t* key, const wchar_t* expected) {
        wchar_t value[24]{};
        return GetPrivateProfileStringW(L"Inputs", key, L"", value, ARRAYSIZE(value), opti.c_str()) &&
               _wcsicmp(value, expected) == 0;
    };
    const bool bind = config_int("OptiScalerDlssOnly", 0) == 1 &&
        input_is(L"EnableDlssInputs", L"true") && input_is(L"EnableXeSSInputs", L"false") &&
        input_is(L"EnableFsr2Inputs", L"false") && input_is(L"EnableFsr3Inputs", L"false") &&
        input_is(L"EnableFfxInputs", L"false");
    NrScheduler::bind_dlss_provider(bind);
    if (bind && config_int("ManageDlssOutput", 0) == 1 && g_start_output < 0)
        g_start_output = g_next_output = DlssOutput::selected(g_addon_dir);
    if (bind) session_log(3, "OptiScaler DLSS-only profile: backend-only calls bound to DLSS");
    s.route = config_int("Route", NR_AUTO);
    s.position = config_int("Position", NR_AUTOPOS);
    s = sanitized(s);
    g_session.set_settings(s);
    g_show_stats = config_int("ShowStats", 0) != 0;
    g_position = s.position;

    g_pack_path = find_pack();
    std::string text;
    g_dump_dir = g_addon_dir + L"\\volta-dlss5-dump";
    if (config_string(kSection, "DumpDir", text) && !text.empty()) {
        const std::wstring path = widen(text.c_str());
        g_dump_dir = is_absolute(path) ? path : g_addon_dir + L"\\" + path;
    }
    const int dump_frame = config_int("DumpFrame", -1);     // testing
#ifdef VOLTA_FRAME_TRACE
    const int count = config_int("TraceFrames", 0);
    trace.limit = count > 0 && count <= 60000 ? unsigned(count) : 0;
    if (trace.limit && config_int("TracePageFaults", 0) == 1) {
        if (enable_page_faults()) session_log(3, "DRED page faults only requested for subsequent D3D12 devices");
        else session_log(2, "could not configure DRED page faults");
    }
    if (trace.limit && config_int("TraceAllocations", 0) == 1) {
        CreateDirectoryW(g_dump_dir.c_str(), nullptr);
        gpu_resource_trace::path = g_dump_dir + L"\\resources.csv";
    }
    trace.pixels = config_int("TracePixels", 0) == 1;
    trace.sweep = count >= 1800 && config_int("TracePositions", 0) == 1;
    const int toggles = config_int("TraceToggles", 0);
    trace.toggles = !trace.sweep && count >= 300 && (toggles == 1 || toggles == 2) ? toggles : 0;
    const int compare = config_int("TraceCompare", 0);
    trace.compare = compare > 0 && compare < count ? unsigned(compare) : 0;
#endif
    if (dump_frame >= 0) g_session.set_auto_dump(g_dump_dir, dump_frame);
    detect_language();
}

void save_settings(const NrSettings& s)
{
#ifdef VOLTA_FRAME_TRACE
    trace.sweep = false; // Stop the temporary sequence on any user change.
    trace.toggles = false;
#endif
    save_int("Enabled", s.enabled ? 1 : 0);
    save_int("View", s.view);
    save_float("Intensity", s.intensity);
    save_float("Tone", s.tone);
    save_float("Structure", s.structure);
    save_int("Style", s.style);
    save_int("Skin", s.skin);
    save_int("Passes", s.passes);
    save_float("EditStrength", s.edit_strength);
    save_float("DeltaPasses", s.delta_passes);
    for (int i = 0; i < 3; ++i) {
        const PassKeys& keys = kPassKeys[i];
        const NrPassSettings& p = s.extra[i];
        save_int(keys.follow, p.follow);
        save_int(keys.customized, p.customized);
        save_int(keys.style, p.style);
        save_float(keys.tone, p.tone);
        save_float(keys.structure, p.structure);
        save_int(keys.skin, p.skin);
    }
    save_int("Width", s.width);
    save_int("Height", s.height);
    save_int("Reuse", s.reuse);
    save_int("Temporal", s.temporal);
    save_float("HdrWhite", s.hdr_white);
    save_int("Route", s.route);
    save_int("Position", s.position);
    save_int("ShowStats", g_show_stats ? 1 : 0);
}

// ------------------------------------------------------------------------------------------------- the hook

// voltanr_hook.dll, injected by dlss5.exe, processes the frames of its target games as well (it works on the
// swap chain the game holds, ReShade's, so its pass also comes before the ReShade effects). Where it is in
// charge the add-on stands by, as the hook cannot be told to. (The loader's global window hook maps the DLL into
// other processes too, where it does nothing: the target list decides. Without the loader's configuration the
// hook only acts in its built-in list of games, a developer setup left aside here.)
bool hook_is_active()
{
    if (!GetModuleHandleW(L"voltanr_hook.dll")) return false;
    bool active = false;
    if (const HANDLE map = OpenFileMappingW(FILE_MAP_READ, FALSE, hook_ipc::kConfigMapName)) {
        if (const void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, sizeof(hook_ipc::HookSharedState))) {
            const auto* state = static_cast<const hook_ipc::HookSharedState*>(view);
            wchar_t exe[MAX_PATH] = {};
            if (state->magic == hook_ipc::kMagic && state->version == hook_ipc::kVersion && GetModuleFileNameW(nullptr, exe, MAX_PATH))
                active = hook_ipc::match_target_list(*state, hook_ipc::basename_of(exe));
            UnmapViewOfFile(view);
        }
        CloseHandle(map);
    }
    return active;
}

// About once a second, and before the engine is started: is the hook in charge here? And if the model pack
// was missing, has it arrived? (It is then loaded without anyone having to press Retry.)
void check_conflict(bool now, bool d3d12)
{
    const ULONGLONG tick = GetTickCount64();
    if (!now && tick - g_conflict_tick < 1000) return;
    g_conflict_tick = tick;
    const bool conflict = d3d12 && hook_is_active();
    if (conflict != g_conflict) {
        g_conflict = conflict;
        g_session.set_standby(conflict ? kHookReason : nullptr);
    }
    if (conflict) return;
    if (g_session.start_engine(g_pack_path)) {      // only the first time
        g_pack_missing = !file_exists(g_pack_path);
    } else if (g_pack_missing && g_session.status().state == NR_ENGINE_FAILED) {
        const std::wstring path = find_pack();
        if (file_ready(path)) {
            g_pack_path = path;
            g_pack_missing = false;
            g_session.retry(path);
        }
    }
}

// ------------------------------------------------------------------------------------------------- hotkeys

struct KeyLatch {
    int vk;
    bool down;
};
KeyLatch g_keys[] = {{VK_F10, false}, {VK_F11, false}, {VK_F7, false}, {VK_F6, false}};
ULONGLONG g_runtime_tick = 0;               // when ReShade's runtime last had the keyboard read

// Is the game in front: the window of a swap chain or, without one to go by, any window of this process.
bool in_front(HWND window)
{
    const HWND foreground = GetForegroundWindow();
    if (!foreground) return false;
    if (window) return GetAncestor(window, GA_ROOT) == foreground;
    DWORD pid = 0;
    GetWindowThreadProcessId(foreground, &pid);
    return pid == GetCurrentProcessId();
}

// Ctrl+Alt+<key>, acted on once per press. down(vk): is that key held?
template <typename Down>
void poll_hotkeys(Down down)
{
    const bool modifiers = down(VK_CONTROL) && down(VK_MENU);
    for (size_t i = 0; i < sizeof(g_keys) / sizeof(g_keys[0]); i++) {
        const bool pressed = modifiers && down(g_keys[i].vk);
        const bool edge = pressed && !g_keys[i].down;
        g_keys[i].down = pressed;
        if (!edge) continue;
        NrSettings s = g_session.settings();
        switch (i) {
        case 0: s.enabled = !s.enabled; break;
        case 1: s.view = s.view == NR_VIEW_SPLIT ? NR_VIEW_RESULT : NR_VIEW_SPLIT; break;
        case 2: g_show_stats = !g_show_stats; break;
        case 3: g_session.request_dump(g_dump_dir); break;
        }
        g_session.set_settings(s);
        save_settings(s);
    }
}

// ------------------------------------------------------------------------------------------------- overlay

const ImVec4 kGreen(0.55f, 0.85f, 0.20f, 1.0f);
const ImVec4 kYellow(1.0f, 0.80f, 0.25f, 1.0f);
const ImVec4 kRed(1.0f, 0.40f, 0.35f, 1.0f);

const char* api_name(int api)
{
    switch (static_cast<reshade::api::device_api>(api)) {
    case reshade::api::device_api::d3d9: return "Direct3D 9";
    case reshade::api::device_api::d3d10: return "Direct3D 10";
    case reshade::api::device_api::d3d11: return "Direct3D 11";
    case reshade::api::device_api::opengl: return "OpenGL";
    case reshade::api::device_api::vulkan: return "Vulkan";
    default: return "another graphics API";
    }
}

const char* state_text(const NrStatus& status, bool enabled)
{
    switch (status.state) {
    case NR_IDLE: return g_other_api ? tr("Unsupported graphics API", "图形接口不受支持") : tr("Waiting for the game", "等待游戏画面");
    case NR_LOADING: return tr("Loading the model pack...", "正在加载模型包…");
    case NR_ENGINE_FAILED: return tr("Could not start", "启动失败");
    case NR_WAITING: return tr("Ready", "已就绪");
    case NR_WRONG_ADAPTER: return tr("Game is on another GPU", "游戏在另一块显卡上");
    case NR_UNSUPPORTED: return tr("Output not supported", "当前输出不受支持");
    case NR_BRIDGE_FAILED: return tr("Switched off after an error", "出错后已关闭");
    case NR_STANDBY: return tr("Standing by", "待命中");
    case NR_ACTIVE: return enabled ? tr("Enabled", "已启用") : tr("Off", "已关闭");
    }
    return "";
}

const char* format_name(int format)
{
    switch (format) {
    case 23: case 24: case 25: return "RGB10A2";
    case 27: case 28: case 29: return "RGBA8";
    case 87: case 90: case 91: return "BGRA8";
    case 9: case 10: return "RGBA16F";
    default: return "?";
    }
}

const char* space_name(int space)
{
    switch (space) {
    case NR_COLOR_SDR: return "SDR";
    case NR_COLOR_HDR10: return "HDR10";
    case NR_COLOR_SCRGB: return "scRGB";
    default: return "HDR";
    }
}

float em(float count) { return ImGui::GetFontSize() * count; }

// An explanation for the item drawn last, shown while the mouse rests on it.
void tip_for_item(const char* tip)
{
    if (tip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled) && ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(em(30.0f));
        ImGui::TextUnformatted(tip);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

// The label of a row; the control follows on the same line.
void row_label(const char* label, const char* tip)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    tip_for_item(tip);
    if (ImGui::GetWindowWidth() >= em(20.0f))
        ImGui::SameLine(em(g_chinese ? 9.0f : 10.0f), -1.0f);
}

// Keep short groups visible. Route and placement labels can be wider than
// ReShade's docked sidebar, especially with a translated interface.
bool choice_row(const char* label, const char* tip, int* value, const char* const* names, int count, bool dropdown = false,
                const char* id = nullptr)
{
    bool changed = false;
    row_label(label, tip);
    ImGui::PushID(id ? id : label);
    if (dropdown || ImGui::GetWindowWidth() < em(34.0f)) {
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##options", names[*value], 0)) {
            for (int i = 0; i < count; i++) {
                if (ImGui::Selectable(names[i], *value == i, 0, ImVec2(0.0f, 0.0f))) {
                    *value = i;
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }
    } else {
        for (int i = 0; i < count; i++) {
            if (i > 0) ImGui::SameLine(0.0f, em(1.2f));
            if (ImGui::RadioButton(names[i], value, i)) changed = true;
            tip_for_item(tip);
        }
    }
    ImGui::PopID();
    return changed;
}

bool slider_row(const char* label, const char* tip, const char* id, float* value, float maximum = 1.0f,
                const char* format = "%.2f")
{
    row_label(label, tip);
    ImGui::SetNextItemWidth(-1.0f);
    const bool changed = ImGui::SliderFloat(id, value, 0.0f, maximum, format, ImGuiSliderFlags_AlwaysClamp);
    tip_for_item(tip);
    return changed;
}

bool style_row(int& style)
{
    const char* const styles[] = {tr("Standard", "标准"), tr("Natural", "自然"), tr("Cinematic", "电影")};
    return choice_row(tr("NR style", "NR 风格"), tr("Select the model's rendering style for this pass.", "选择这一遍的渲染风格。"),
                      &style, styles, 3, false, "style");
}

bool look_rows(float& tone, float& structure, int& skin)
{
    bool changed = slider_row(tr("NR local tone", "NR 局部色调"),
                              tr("Adjust local lighting and contrast.", "调整局部光照和对比度。"), "##tone", &tone);
    if (slider_row(tr("NR structure", "NR 结构"), tr("Adjust how much the model changes shapes and details.",
                                                    "调整模型对形状与细节的改动程度。"), "##structure", &structure))
        changed = true;
    const char* tip = tr("Lower this value to reduce changes to faces. 100 uses the standard treatment.",
                         "调低可减少对人物面部的改动。100 为标准处理。");
    row_label(tr("NR Skin", "NR 皮肤"), tip);
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::SliderInt("##skin", &skin, 0, 100, "%d", ImGuiSliderFlags_AlwaysClamp)) changed = true;
    tip_for_item(tip);
    return changed;
}

bool pass_count_row(int& passes)
{
    const char* tip = tr("Run the model 1 to 4 times on the same frame. Each pass uses the previous result and adds GPU time.",
                         "同一帧连续推理 1–4 遍。每遍使用上一遍的结果，增加遍数会增加 GPU 耗时。");
    row_label(tr("NR Passes", "NR 多遍处理"), tip);
    const float side = ImGui::GetFrameHeight(), gap = em(0.35f);
    const int previous = passes;
    ImGui::BeginDisabled(passes <= 1);
    if (ImGui::Button("-##less", ImVec2(side, side))) --passes;
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, gap);
    ImGui::SetNextItemWidth(-side - gap - 1.0f);
    ImGui::SliderInt("##passes", &passes, 1, 4, "%d", ImGuiSliderFlags_AlwaysClamp);
    tip_for_item(tip);
    ImGui::SameLine(0.0f, gap);
    ImGui::BeginDisabled(passes >= 4);
    if (ImGui::Button("+##more", ImVec2(side, side))) ++passes;
    ImGui::EndDisabled();
    return previous != passes;
}

bool extra_pass_rows(NrSettings& s)
{
    bool changed = false;
    for (int n = 2; n <= s.passes; ++n) {
        NrPassSettings& p = s.extra[n - 2];
        ImGui::PushID(n);
        char title[96];
        const char* follow = tr("Same as Pass 1", "跟随第 1 遍");
        std::snprintf(title, sizeof(title), tr("Pass %d   /   %s###pass", "第 %d 遍   /   %s###pass"), n,
                      p.follow ? follow : tr("Custom", "单独设置"));
        ImGui::SetNextItemOpen(!p.follow, ImGuiCond_Once);
        if (ImGui::CollapsingHeader(title, ImGuiTreeNodeFlags_None)) {
            if (ImGui::Checkbox(tr("Same as Pass 1###follow", "跟随第 1 遍###follow"), &p.follow)) {
                if (!p.follow && !p.customized) {
                    p.style = s.style;
                    p.tone = s.tone;
                    p.structure = s.structure;
                    p.skin = s.skin;
                    p.customized = true;
                }
                changed = true;
            }
            tip_for_item(tr("Turn this off to edit this pass. Your custom settings are kept while following Pass 1.",
                            "取消跟随后可单独编辑这一遍。重新跟随第 1 遍时，原有的自定义设置仍会保留。"));
            // Display the live values of pass 1 without overwriting the saved custom look.
            ImGui::BeginDisabled(p.follow);
            if (style_row(p.follow ? s.style : p.style)) changed = true;
            if (look_rows(p.follow ? s.tone : p.tone, p.follow ? s.structure : p.structure, p.follow ? s.skin : p.skin))
                changed = true;
            ImGui::EndDisabled();
        }
        ImGui::PopID();
    }
    return changed;
}

// Where the frames of the runtime's swap chain are processed at the moment.
int last_place(reshade::api::effect_runtime* runtime)
{
    const uint64_t swapchain = runtime ? runtime->get_native() : 0;
    int place = kPlaceNone;
    AcquireSRWLockShared(&g_frames_lock);
    for (const ChainFrame& frame : g_frames)
        if (frame.swapchain && (frame.swapchain == swapchain || (!swapchain && frame.place != kPlaceNone))) place = frame.place;
    ReleaseSRWLockShared(&g_frames_lock);
    return place;
}

const char* place_text(int place)
{
    switch (place) {
    case kPlaceEffects: return tr("after the ReShade effects", "在 ReShade 滤镜之后");
    case kPlaceMarker: return tr("at VoltaDLSS5 among the effects", "在滤镜列表里 VoltaDLSS5 的位置");
    case kPlacePresent:
        if (g_position == kAfterEffects) return tr("no ReShade effects are active", "当前没有启用的 ReShade 滤镜");
        return tr("before the ReShade effects", "在 ReShade 滤镜之前");
    default: return "";
    }
}

// The marker technique of VoltaDLSS5.fx: not loaded, loaded but switched off, or switched on.
enum MarkerState { kMarkerMissing = 0, kMarkerOff = 1, kMarkerOn = 2 };
int g_marker_state = kMarkerMissing;
ULONGLONG g_marker_tick = 0;

bool is_marker(reshade::api::effect_runtime* runtime, reshade::api::effect_technique technique)
{
    char name[64] = {};
    size_t size = sizeof(name);
    runtime->get_technique_name(technique, name, &size);
    name[sizeof(name) - 1] = '\0';
    return std::strcmp(name, kMarkerTechnique) == 0;
}

int marker_state(reshade::api::effect_runtime* runtime)
{
    int state = kMarkerMissing;
    if (!runtime) return state;
    runtime->enumerate_techniques(
        nullptr,
        [](reshade::api::effect_runtime* rt, reshade::api::effect_technique technique, void* user) {
            if (!is_marker(rt, technique)) return;
            int* found = static_cast<int*>(user);
            const int here = rt->get_technique_state(technique) ? kMarkerOn : kMarkerOff;
            if (here > *found) *found = here;
        },
        &state);
    return state;
}

// Switches the marker technique on, as ticking it in ReShade's list of effects does (the preset keeps it).
void enable_marker(reshade::api::effect_runtime* runtime)
{
    runtime->enumerate_techniques(
        nullptr,
        [](reshade::api::effect_runtime* rt, reshade::api::effect_technique technique, void*) {
            if (is_marker(rt, technique) && !rt->get_technique_state(technique)) rt->set_technique_state(technique, true);
        },
        nullptr);
    runtime->save_current_preset();
}

// The state, the switch, and what is wrong if something is.
bool draw_header(const NrStatus& status, NrSettings& s)
{
    bool changed = false;
    const bool bad = status.state == NR_ENGINE_FAILED || status.state == NR_BRIDGE_FAILED;
    const bool good = status.state == NR_ACTIVE && s.enabled;
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(bad ? kRed : (good ? kGreen : kYellow), "%s", state_text(status, s.enabled));
    ImGui::SameLine(status.state == NR_ACTIVE ? em(6.0f) : 0.0f, em(1.5f));
    if (ImGui::Checkbox(tr("Enable DLSS 5  (Ctrl+Alt+F10)", "启用 DLSS 5  (Ctrl+Alt+F10)"), &s.enabled)) changed = true;

    switch (status.state) {
    case NR_IDLE:
        if (g_other_api)
            ImGui::TextWrapped(tr("This game renders with %s. The add-on supports Direct3D 11 and 12.",
                                  "这个游戏使用 %s 渲染，本插件支持 Direct3D 11 和 12。"),
                               api_name(g_other_api));
        break;
    case NR_ENGINE_FAILED:
        ImGui::TextWrapped("%s", tr("Could not load the model or start the NR engine.", "无法加载模型或启动 NR 引擎。"));
        ImGui::TextWrapped("%s", status.message.c_str());
        if (!file_exists(g_pack_path))
            ImGui::TextWrapped("%s", tr("Put the model pack vdlss_small.pack next to volta-dlss5.addon64 (or correct PackPath in ReShade.ini). "
                                        "It is loaded as soon as it is there.",
                                        "请把模型包 vdlss_small.pack 放到 volta-dlss5.addon64 旁边（或改正 ReShade.ini 里的 PackPath），放好后会自动加载。"));
        break;
    case NR_WRONG_ADAPTER:
        ImGui::TextWrapped(tr("The game renders on another GPU than %s. Set it to \"High performance\" in Windows Settings > System > "
                              "Display > Graphics, then restart the game.",
                              "游戏没有在 %s 上渲染。请在 Windows 设置 > 系统 > 屏幕 > 图形设置里把游戏设为“高性能”，然后重启游戏。"),
                           status.device.c_str());
        break;
    case NR_UNSUPPORTED:
        if (status.color_space == NR_COLOR_OTHER)
            ImGui::TextWrapped("%s", tr("This kind of HDR output (HLG) is not supported: HDR10 and scRGB are.",
                                        "不支持这种 HDR 输出（HLG），目前支持的是 HDR10 和 scRGB。"));
        else {
            ImGui::TextWrapped("%s", tr("NR cannot process the current game output.", "NR 无法处理游戏当前的画面输出。"));
            ImGui::TextWrapped("%s", status.message.c_str());
        }
        break;
    case NR_BRIDGE_FAILED:
        ImGui::TextWrapped("%s", tr("NR stopped while processing the frame. Check the details below and retry.",
                                    "处理画面时 NR 已停止。请查看下方详情后重试。"));
        ImGui::TextWrapped("%s", status.message.c_str());
        break;
    case NR_STANDBY:
        ImGui::TextWrapped("%s", tr("dlss5.exe (voltanr_hook.dll) is in charge of this game, so the add-on stands by. To let the add-on do "
                                    "the work instead, close dlss5.exe and restart the game.",
                                    "这个游戏已由 dlss5.exe（voltanr_hook.dll）接管，插件处于待命状态。想改由插件处理：关闭 dlss5.exe 后重启游戏。"));
        break;
    default:
        break;
    }
    if (bad && ImGui::Button(tr("Retry", "重试"), ImVec2(0.0f, 0.0f))) {
        g_pack_path = find_pack();
        g_pack_missing = !file_exists(g_pack_path);
        g_session.retry(g_pack_path);
    }
    return changed;
}

// The tab of ReShade's overlay.
// Keep the label independent of fast per-frame timing fluctuations. The raw
// timings still go to the diagnostic CSV. ReShade may present on different workers.
double displayed_ms(const NrStatus& status)
{
#ifdef VOLTA_FRAME_TRACE
    if (trace.compare && trace.serial <= trace.compare) return status.gpu_ms;
#endif
    return status.display_ms;
}

void draw_panel(reshade::api::effect_runtime* runtime)
{
    refresh_language();
    const ULONGLONG tick = GetTickCount64();
    ImGui::SetWindowSize(ImVec2(em(36.0f), em(34.0f)), ImGuiCond_FirstUseEver);     // where an older layout leaves it floating

    const NrStatus status = g_session.status();
    NrSettings s = g_session.settings();
    bool changed = draw_header(status, s);
    const int place = last_place(runtime);
    if (tick - g_marker_tick >= 500) {          // is the marker technique there, and switched on?
        g_marker_tick = tick;
        g_marker_state = marker_state(runtime);
    }

    if (status.back_width) {
        ImGui::TextDisabled("D3D%d  %ux%u  %s  %s  %s", status.api, status.back_width, status.back_height, format_name(status.back_format),
                            space_name(status.color_space), status.device.c_str());
    } else if (!status.device.empty()) {
        ImGui::TextDisabled("%s", status.device.c_str());
    }
    const bool running = s.enabled && s.view != NR_VIEW_ORIGINAL;
    if (status.state == NR_ACTIVE && !running) {
        ImGui::TextDisabled("%s  %.0f fps", tr("NR off", "NR 已关闭"), status.fps);
    } else if (status.state == NR_ACTIVE && status.paused) {
        ImGui::TextDisabled("%s  %.0f fps", tr("NR paused", "NR 已暂停"), status.fps);
    } else if (status.state == NR_ACTIVE && s.enabled && s.view != NR_VIEW_ORIGINAL && status.work_width) {
        ImGui::Text("NR %.1f ms", displayed_ms(status));
        ImGui::SameLine(em(9.0f), -1.0f);
        const char* where = status.stage == NR_PRE ? tr("Before upscale", "超分前") :
                            status.stage == NR_POST ? tr("After upscale", "超分后") :
                            s.position == NR_AUTOPOS ? tr("Present before effects", "Present · 滤镜前") : place_text(place);
        ImGui::TextDisabled("%.0f fps  %dx%d  %s", status.fps, status.work_width, status.work_height, where);
    } else if (status.state == NR_ACTIVE) {
        ImGui::TextDisabled("%s", tr("Waiting for first NR frame", "等待首帧 NR"));
    }

    ImGui::SeparatorText("Neural Rendering");
    {
        const char* const views[] = {"NR", tr("Original", "原始"), tr("Split", "分屏")};
        if (choice_row(tr("View", "视图"), tr("Split shows the game's own picture in the left half (Ctrl+Alt+F11).", "分屏：左半边是游戏原始画面 (Ctrl+Alt+F11)。"),
                       &s.view, views, 3))
            changed = true;
    }
    if (slider_row(tr("NR strength", "NR 强度"), tr("Blend the final result with the original picture after all passes.",
                                                   "所有遍数处理完毕后，调整最终结果与游戏原画面的混合比例。"),
                   "##intensity", &s.intensity))
        changed = true;
    if (style_row(s.style)) changed = true;
    {
        // processing resolution: one of the pack's that fit into the back buffer, or the largest of those
        char preview[48];
        if (s.width > 0) std::snprintf(preview, sizeof(preview), "%dx%d", s.width, s.height);
        else if (status.work_width > 0) std::snprintf(preview, sizeof(preview), "%s (%dx%d)", tr("Auto", "自动"), status.work_width, status.work_height);
        else std::snprintf(preview, sizeof(preview), "%s", tr("Auto", "自动"));
        row_label(tr("NR resolution", "NR 分辨率"), tr("Only changes NR inference. The game controls upscaling. Lower is faster.",
                                                     "只调整 NR 推理分辨率。超分输入和输出由游戏控制。越低越快。"));
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##resolution", preview, 0)) {
            if (ImGui::Selectable(tr("Auto", "自动"), s.width == 0, 0, ImVec2(0.0f, 0.0f))) {
                s.width = s.height = 0;
                changed = true;
            }
            for (const auto& plan : status.plans) {
                const bool selected = s.width == plan.first && s.height == plan.second;
                const bool fits = !status.back_width || (unsigned(plan.first) <= status.back_width && unsigned(plan.second) <= status.back_height);
                if (!fits && !selected) continue;
                char name[32];
                std::snprintf(name, sizeof(name), "%dx%d", plan.first, plan.second);
                if (ImGui::Selectable(name, selected, 0, ImVec2(0.0f, 0.0f))) {
                    s.width = plan.first;
                    s.height = plan.second;
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }
    }
    {
        const char* const routes[] = {tr("Auto", "自动检测"), "DLSS", "FSR", "XeSS", "Universal Present"};
        if (choice_row(tr("Game input", "接入方式"),
                       tr("Auto follows the game. Locking an unavailable input pauses NR.",
                          "自动跟随游戏。锁定的接口不可用时暂停 NR。"),
                       &s.route, routes, 5, true)) changed = true;
        if (g_start_output >= 0 && (s.route == NR_AUTO || s.route == NR_DLSS)) {
            const char* const choices[] = {tr("Off", "关闭"), "FSR", "XeSS"};
            int next = g_next_output;
            if (choice_row(tr("DLSS output", "DLSS 超分"),
                           tr("Only affects DLSS input. Off requests native 1:1 without temporal AA. Restart the game to apply.",
                              "只影响 DLSS 接管。关闭时请求原生分辨率直通，不做时域抗锯齿。修改后重启游戏生效。"),
                           &next, choices, 3)) {
                g_output_failed = !DlssOutput::save(g_addon_dir, next);
                if (!g_output_failed) g_next_output = next;
                session_log(g_output_failed ? 2 : 3, g_output_failed ? "DLSS output selection could not be saved" :
                            next == DlssOutput::Native ? "DLSS output for next launch: native 1:1" :
                            next == DlssOutput::Fsr ? "DLSS output for next launch: FSR" : "DLSS output for next launch: XeSS");
            }
            if (g_output_failed)
                ImGui::TextColored(kYellow, "%s", tr("Cannot save. Check provider files and write access.", "保存失败，请检查后端文件和写入权限。"));
            else if (g_next_output != g_start_output)
                ImGui::TextColored(kYellow, tr("Restart to apply. Current setting: %s", "重启游戏后生效，当前设置为 %s"), choices[g_start_output]);
            else if (status.route == NR_DLSS && g_start_output == DlssOutput::Native && status.backend == NR_XESS)
                ImGui::TextColored(kYellow, "%s", tr("1:1 unavailable. XeSS is still active.", "无法原生直通，仍在使用 XeSS。"));
            else if (g_start_output == DlssOutput::Native)
                ImGui::TextDisabled("%s", tr("Native 1:1 requested. No temporal AA.", "请求原生 1:1 直通，不做时域抗锯齿。"));
            else
                ImGui::TextDisabled("%s", tr("DLSS input only. Restart to change.", "仅对 DLSS 接管生效，修改后重启游戏。"));
        }
        const char* const positions[] = {tr("Present before effects", "Present · 滤镜前"), tr("Present after effects", "Present · 滤镜后"),
            tr("Present at marker", "Present · 自定义位置"), tr("Before upscale", "超分前"), tr("After upscale", "超分后"), tr("Auto", "自动")};
        if (s.route == NR_PRESENT && g_position > NR_MARKER) g_position = NR_BEFORE_FX;
        if (choice_row(tr("NR position", "NR 执行位置"),
                       tr("Auto starts after upscaling once motion and depth are stable. If depth drops out, motion keeps NR on the scene. Drag VoltaDLSS5 between filters for custom order.",
                          "自动模式在运动和深度稳定后选择超分后。仅深度中断时，仍用运动矢量保持超分后处理。自定义时拖动滤镜列表中的 VoltaDLSS5。"),
                       &g_position, positions, s.route == NR_PRESENT ? 3 : 6, true)) changed = true;
        s.position = g_position;
        if (status.state == NR_ACTIVE) {
            const char* unknown = tr("None detected", "未检测到");
            if (!running || s.route == NR_PRESENT)
                ImGui::TextDisabled("%s", tr("Upscaler detection off", "已关闭超分检测"));
            else
                ImGui::TextDisabled("%s  %s     %s  %s", status.bound_input ? tr("OptiScaler input", "OptiScaler 配置输入") :
                                    tr("Detected input", "检测到的游戏输入"), status.route ? NrScheduler::name(status.route) : unknown,
                                    tr("Backend", "超分后端"), status.backend == NR_NATIVE ? tr("Native 1:1", "原生 1:1") :
                                    status.backend ? NrScheduler::name(status.backend) : unknown);
            if (running && s.route != NR_PRESENT && status.render_w && status.output_w)
                ImGui::TextDisabled(tr("Upscale  %ux%u -> %ux%u", "超分  %ux%u -> %ux%u"),
                                    status.render_w, status.render_h, status.output_w, status.output_h);
            else
                ImGui::TextDisabled("%s", tr("Upscale  --", "超分  --"));
            // Always reserve one line. In particular, never insert a warning on
            // rendered frames and remove it on intervening generated frames.
            if (!running)
                ImGui::TextDisabled("%s", tr("Showing the original frame", "显示原始画面"));
            else if (status.route_reason == "projected")
                ImGui::TextDisabled("%s", tr("Scene already processed. Skipping Present.", "场景已处理，本帧跳过 Present。"));
            else if (status.paused && s.route >= NR_DLSS && s.route <= NR_XESS && status.route && status.route != s.route) {
                ImGui::TextColored(kYellow, tr("Locked to %s. Game uses %s. Select Auto.",
                                              "已锁定 %s，游戏使用 %s。可选自动检测。"),
                                   NrScheduler::name(s.route), NrScheduler::name(status.route));
            } else if (status.route_reason == "r11g11b10" && status.paused) {
                ImGui::TextColored(kYellow, "%s", tr("Rebuild the model pack for R11G11B10F or select Present.",
                                                    "请更新模型包以支持 R11G11B10F，或选择 Present。"));
            } else if (status.paused) {
                ImGui::TextColored(kYellow, "%s", tr("Requested input or position unavailable. Try Present.",
                                                    "指定的输入或位置不可用，可改用 Present。"));
            }
            else if (status.route_reason == "r11g11b10")
                ImGui::TextDisabled("%s", tr("NR at Present. Rebuild the pack for R11G11B10F scenes.",
                                            "NR 在 Present 运行。请更新模型包以支持 R11G11B10F。"));
            else if (status.stage == NR_PRE || status.stage == NR_POST) {
                if (!status.scene_applied)
                    ImGui::TextDisabled("%s", tr("Seeding scene history", "正在建立场景历史"));
                else if (status.scene_depth)
                    ImGui::TextDisabled("%s", tr("Scene  -1 frame  |  Motion + depth rejection", "场景增量延迟一帧  |  运动对齐 + 深度遮挡检测"));
                else
                    ImGui::TextColored(kYellow, "%s", tr("Scene  -1 frame  |  Motion, no depth", "场景增量延迟一帧  |  运动对齐，无深度保护"));
            }
            else if (status.route_reason == "no_depth")
                ImGui::TextDisabled("%s", status.motion ?
                    tr("Present with motion vectors. No usable depth.", "深度不可用，Present 继续使用运动矢量。") :
                    tr("Same-frame Present (no usable depth)", "深度不可用，使用同帧 Present"));
            else if (status.route_reason == "no_motion")
                ImGui::TextDisabled("%s", tr("Present until motion vectors are stable", "运动矢量尚未稳定，使用 Present"));
            else if (status.route_reason == "no_scene")
                ImGui::TextDisabled("%s", tr("Present (upscaled scene unavailable)", "超分后场景不可用，使用 Present"));
            else if (status.route_reason == "reset")
                ImGui::TextDisabled("%s", tr("Present (upscaler reset history)", "超分器已重置历史，使用 Present"));
            else if (status.route_reason == "warming")
                ImGui::TextDisabled("%s", tr("Present until the scene input is stable", "等待场景输入稳定，暂用 Present"));
            else
                ImGui::TextDisabled("%s", s.position == NR_AUTOPOS ?
                    tr("Universal Present (no continuous scene input)", "当前使用 Universal Present，未获得连续可用的场景输入。") :
                    tr("Universal Present (same frame)", "当前使用 Universal Present，同帧处理。"));
        }
#ifdef VOLTA_FRAME_TRACE
        trace.event("panel", runtime->get_native(), nullptr, place, int(ImGui::GetCursorPosY()));
#endif
        if (g_position == kAtMarker && g_marker_state != kMarkerOn) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(kYellow, "%s",
                               g_marker_state == kMarkerMissing
                                   ? tr("VoltaDLSS5.fx is not among ReShade's effects: copy it into the Shaders folder (reshade-shaders\\Shaders) and "
                                        "reload the effects. Until then DLSS 5 runs before the effects.",
                                        "ReShade 的滤镜里没有 VoltaDLSS5.fx：请把它复制到着色器目录（reshade-shaders\\Shaders）并重新加载滤镜。在此之前 DLSS 5 在滤镜之前执行。")
                                   : tr("\"VoltaDLSS5\" is switched off in ReShade's list of effects (Home tab): switch it on and drag it to where "
                                        "DLSS 5 should run. Until then DLSS 5 runs before the effects.",
                                        "ReShade 主页滤镜列表里的“VoltaDLSS5”还没有启用：请启用它，并拖到希望 DLSS 5 执行的位置。在此之前 DLSS 5 在滤镜之前执行。"));
            ImGui::PopTextWrapPos();
            if (g_marker_state == kMarkerOff && runtime && ImGui::Button(tr("Switch on VoltaDLSS5", "启用 VoltaDLSS5"), ImVec2(0.0f, 0.0f))) {
                enable_marker(runtime);
                g_marker_tick = 0;      // look again with the next frame
            }
        } else if (g_position == kAtMarker) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("%s", tr("Drag \"VoltaDLSS5\" in ReShade's list of effects (Home tab): effects above it are part of the picture "
                                         "DLSS 5 works on, effects below it are applied to the result.",
                                         "在 ReShade 主页的滤镜列表里拖动“VoltaDLSS5”：排在它上面的滤镜先于 DLSS 5 生效，排在它下面的滤镜作用在 DLSS 5 的结果上。"));
            ImGui::PopTextWrapPos();
        }
    }
    {
        const char* const cadence[] = {tr("Every frame", "每帧"), "1/2", "1/3"};
        const bool scene = s.position == NR_PRE || s.position == NR_POST ||
                           (s.position == NR_AUTOPOS && running && status.stage == NR_POST);
        int every = 0;
        ImGui::BeginDisabled(scene);
        if (choice_row(tr("Network runs", "网络运行"),
                       tr("1/2 and 1/3 apply the last result again on the frames in between: faster, slightly laggy lighting in fast motion.",
                          "1/2 与 1/3 在中间帧复用上一次的结果：更快，但快速转动镜头时光影略有滞后。"),
                       scene ? &every : &s.reuse, cadence, 3))
            changed = true;
        ImGui::EndDisabled();
    }

    ImGui::SeparatorText(tr("Look", "外观"));
    {
        const char* const modes[] = {tr("Off", "关闭"), tr("Zero motion", "零运动"), tr("Auto", "自动")};
        if (choice_row(tr("Model history", "模型历史帧"),
                       tr("Auto uses motion and depth from D3D12 adapters when available. Scene delta projection always needs motion, even with network history off.",
                          "自动模式使用 D3D12 适配器提供的运动和深度。关闭网络历史后，超分前后仍需要运动矢量来对齐增量。"),
                       &s.temporal, modes, 3)) changed = true;
        if (status.state == NR_ACTIVE) {
            if (status.paused || !running)
                ImGui::TextDisabled("%s", tr("Model history paused", "模型历史帧已暂停"));
            else if (s.temporal == VD_TEMPORAL_OFF)
                ImGui::TextDisabled("%s", tr("Model history off", "模型不读取历史帧"));
            else if (s.temporal == VD_TEMPORAL_ZERO)
                ImGui::TextDisabled("%s", tr("Model history without motion", "模型使用历史帧，不输入运动矢量"));
            else if (status.motion && status.observed_mw)
                ImGui::TextDisabled(tr("Model uses %ux%u motion vectors%s", "模型使用 %ux%u 运动矢量%s"),
                    status.observed_mw, status.observed_mh, status.depth ? tr(" and depth", "和深度遮挡检测") : "");
            else if (status.motion)
                ImGui::TextDisabled("%s", status.depth ? tr("Motion vectors and depth active", "正在使用运动矢量和深度遮挡检测") :
                                                         tr("Motion vectors active", "正在使用运动矢量"));
            else if (status.observed_mw)
                ImGui::TextDisabled(status.frame_generation == 1 ?
                    tr("%ux%u vectors detected, using zero motion. Try disabling FG.",
                       "检测到 %ux%u 运动矢量，当前用零运动。可尝试关闭帧生成。") :
                    tr("%ux%u vectors detected but unavailable. Using zero motion.",
                       "检测到 %ux%u 运动矢量，当前无法使用，按零运动处理。"),
                    status.observed_mw, status.observed_mh);
            else
                ImGui::TextDisabled("%s", tr("No motion vectors detected. Using zero motion.", "未检测到运动矢量，按零运动处理。"));
        }
    }
    if (look_rows(s.tone, s.structure, s.skin)) changed = true;
    if (pass_count_row(s.passes)) changed = true;
    if (slider_row(tr("Multi-Pass Delta", "多遍增量"),
                   tr("Repeat the changes from the last pass without running the model again. Works with one pass too.",
                      "额外叠加最后一遍的改动，不增加推理次数。只处理一遍时也可用。"),
                   "##delta-passes", &s.delta_passes, 3.0f, s.delta_passes == 0.0f ? tr("Off", "关闭") : "%.2f"))
        changed = true;
    if (extra_pass_rows(s)) changed = true;

    ImGui::SeparatorText(tr("Fine-tune", "精细调整"));
    if (slider_row(tr("Edit Strength", "编辑强度"),
                   tr("Scale the brightness and color changes after each pass. 0 removes the changes, 1 keeps them and 2 doubles them.",
                      "调整每遍推理后的明暗和色彩变化。0 去掉变化，1 保留原效果，2 将变化幅度加倍。"),
                   "##edit-strength", &s.edit_strength, 2.0f))
        changed = true;
    if (status.color_space == NR_COLOR_HDR10 || status.color_space == NR_COLOR_SCRGB) {
        // Keep the same layout across resets, route changes and bypass. Only
        // the Present path uses the display's paper white.
        ImGui::BeginDisabled(s.position == NR_PRE || s.position == NR_POST ||
                             (s.position == NR_AUTOPOS && running && status.stage == NR_POST));
        // The network sees an HDR picture relative to this brightness: what is as bright is its white.
        const char* tip = tr("The brightness of white in the game's HDR picture: set it to the game's \"paper white\" (HDR brightness). "
                             "Auto is 203 nits.",
                             "游戏 HDR 画面里“白”的亮度：请设成游戏里的“纸白 / Paper White”（HDR 亮度）。自动为 203 尼特。");
        const float in_use = status.white_nits > 0.0f ? status.white_nits : VD_DEFAULT_WHITE_NITS;
        bool automatic = s.hdr_white <= 0.0f;
        float nits = automatic ? in_use : s.hdr_white;
        row_label(tr("HDR white", "HDR 基准白"), tip);
        if (ImGui::Checkbox(tr("Auto##hdr-white", "自动##hdr-white"), &automatic)) {
            s.hdr_white = automatic ? 0.0f : in_use;
            changed = true;
        }
        tip_for_item(tip);
        ImGui::SameLine(0.0f, em(1.0f));
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::BeginDisabled(automatic);
        if (ImGui::SliderFloat("##hdr-white-nits", &nits, kWhiteMin, kWhiteMax, "%.0f nits", ImGuiSliderFlags_AlwaysClamp)) {
            s.hdr_white = nits;
            changed = true;
        }
        ImGui::EndDisabled();
        tip_for_item(tip);
        ImGui::EndDisabled();
    }

    ImGui::SeparatorText(tr("Diagnostics", "诊断"));
    if (ImGui::Checkbox(tr("Statistics on screen  (Ctrl+Alt+F7)", "屏幕上显示性能统计  (Ctrl+Alt+F7)"), &g_show_stats)) changed = true;
    if (ImGui::Button(tr("Dump a frame  (Ctrl+Alt+F6)", "导出诊断帧  (Ctrl+Alt+F6)"), ImVec2(0.0f, 0.0f))) g_session.request_dump(g_dump_dir);
    if (ImGui::GetWindowWidth() >= em(32.0f)) ImGui::SameLine(0.0f, em(1.0f));
    if (ImGui::Button(tr("Restore defaults", "恢复默认设置"), ImVec2(0.0f, 0.0f))) {
        const NrSettings defaults;
        s.view = defaults.view;
        s.intensity = defaults.intensity;
        s.tone = defaults.tone;
        s.structure = defaults.structure;
        s.style = defaults.style;
        s.skin = defaults.skin;
        s.passes = defaults.passes;
        s.edit_strength = defaults.edit_strength;
        s.delta_passes = defaults.delta_passes;
        for (auto& p : s.extra) p = NrPassSettings{};
        s.width = s.height = 0;
        s.reuse = defaults.reuse;
        s.temporal = defaults.temporal;
        s.hdr_white = defaults.hdr_white;
        s.route = defaults.route;
        s.position = g_position = defaults.position;
        changed = true;
    }
    ImGui::PushTextWrapPos(0.0f);       // paths can be long
    if (g_session.last_dump() >= 0)
        ImGui::TextDisabled("%s %s\\frame%03ld", tr("Last dump:", "最近导出："), narrow(g_dump_dir).c_str(), g_session.last_dump());
    ImGui::TextDisabled("%s %s", tr("Model pack:", "模型包："), narrow(g_pack_path).c_str());
    ImGui::PopTextWrapPos();

    if (changed) {
        s = sanitized(s);
        g_session.set_settings(s);
        save_settings(s);
    }
}

// The entry in the list of ReShade's Add-ons tab (collapsed until the user opens it): the state and the switch.
void draw_addon_entry(reshade::api::effect_runtime*)
{
    refresh_language();
    const NrStatus status = g_session.status();
    NrSettings s = g_session.settings();
    if (draw_header(status, s)) {
        g_session.set_settings(s);
        save_settings(s);
    }
    ImGui::TextDisabled("%s", tr("All settings: the \"Volta DLSS 5\" tab of this overlay.", "全部设置在本界面的“Volta DLSS 5”标签页里。"));
}

// Statistics in the top left corner, drawn by ReShade after its effects (so no filter touches the text).
void on_overlay([[maybe_unused]] reshade::api::effect_runtime* runtime)
{
    if (!g_show_stats) return;
    refresh_language();
    const NrStatus status = g_session.status();
    const NrSettings s = g_session.settings();
    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_Always, ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.55f);
#ifdef VOLTA_FRAME_TRACE
    if (!trace.compare || trace.serial > trace.compare)
#endif
        ImGui::SetNextWindowSize(ImVec2(em(30.0f), 0.0f), ImGuiCond_Always);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoDocking;
    const bool visible = ImGui::Begin("##volta-dlss5-stats", nullptr, flags);
#ifdef VOLTA_FRAME_TRACE
    trace.event("stats", runtime->get_native(), nullptr, last_place(runtime), int(visible));
#endif
    if (visible) {
        if (status.paused) {
            ImGui::Text(tr("NR paused  %.0f fps", "NR 已暂停  %.0f fps"), status.fps);
        } else if (status.state == NR_ACTIVE && s.enabled && s.view != NR_VIEW_ORIGINAL && status.work_width) {
            char cadence[32] = "";
            if (status.scene_applied) std::snprintf(cadence, sizeof(cadence), "%s", tr("  delta -1f", "  增量延迟 1 帧"));
            else if (s.reuse > 0) std::snprintf(cadence, sizeof(cadence), "  (1/%d)", s.reuse + 1);
            ImGui::Text("DLSS 5  %dx%d  %.0f fps  %.1f ms%s%s", status.work_width, status.work_height, status.fps, displayed_ms(status), cadence,
                        s.view == NR_VIEW_SPLIT ? tr("  SPLIT", "  分屏") : "");
            if (s.passes > 1 || s.skin != 100 || s.delta_passes > 0.0f || s.edit_strength != 1.0f)
                ImGui::Text(tr("Passes %d  |  Delta +%.2f  |  Edit %.2f  |  Skin %d", "%d 遍  |  增量 +%.2f  |  编辑 %.2f  |  皮肤 %d"),
                            s.passes, s.delta_passes, s.edit_strength, s.skin);
        } else if (status.state == NR_ACTIVE) {
            ImGui::Text(tr("DLSS 5 OFF  %.0f fps", "DLSS 5 已关闭  %.0f fps"), status.fps);
        } else {
            ImGui::Text("DLSS 5: %s", state_text(status, s.enabled));
        }
    }
    ImGui::End();
#ifdef VOLTA_FRAME_TRACE
    // Exercise the production panel without blocking keyboard or mouse input.
    const unsigned id = trace.serial.load();
    if ((trace.sweep && id >= 350 && id <= 1750) || (trace.toggles && id >= 60 && id <= 300)) {
        ImGui::SetNextWindowPos(ImVec2(12.0f, em(5.0f)), ImGuiCond_Always, ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(em(39.0f), em(44.0f)), ImGuiCond_Always);
        if (ImGui::Begin("Volta NR - position test", nullptr, ImGuiWindowFlags_NoSavedSettings |
                ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoDocking))
            draw_panel(runtime);
        ImGui::End();
    }
#endif
}

// ------------------------------------------------------------------------------------------------- events

bool supported(reshade::api::device_api api)
{
    return api == reshade::api::device_api::d3d11 || api == reshade::api::device_api::d3d12;
}

void on_execute(reshade::api::command_queue* queue, reshade::api::command_list* list)
{
    if (queue->get_device()->get_api() == reshade::api::device_api::d3d12) {
        NrScheduler::submitted(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()),
                               reinterpret_cast<ID3D12CommandList*>(list->get_native()));
        motion_feed::submitted(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()),
                               reinterpret_cast<ID3D12CommandList*>(list->get_native()));
    }
}

void on_list_reset(reshade::api::command_list* list)
{
    if (list->get_device()->get_api() == reshade::api::device_api::d3d12) {
        NrScheduler::discarded(reinterpret_cast<ID3D12CommandList*>(list->get_native()));
        motion_feed::discarded(reinterpret_cast<ID3D12CommandList*>(list->get_native()));
    }
}

NrTarget native_target(reshade::api::device_object* chain, reshade::api::command_queue* queue)
{
    NrTarget target{};
    target.chain = reinterpret_cast<IDXGISwapChain*>(chain->get_native());
    auto* device = chain->get_device();
    if (device->get_api() == reshade::api::device_api::d3d11) {
        target.device11 = reinterpret_cast<ID3D11Device*>(device->get_native());
    } else {
        target.device12 = reinterpret_cast<ID3D12Device*>(device->get_native());
        target.queue12 = reinterpret_cast<ID3D12CommandQueue*>(queue->get_native());
    }
    return target;
}

void on_init_swapchain(reshade::api::swapchain* swapchain, bool)
{
    const reshade::api::device_api api = swapchain->get_device()->get_api();
    if (!supported(api)) {
        if (g_other_api != int(api)) {
            g_other_api = int(api);
            reshade::log::message(reshade::log::level::warning, (std::string("this game renders with ") + api_name(g_other_api) +
                                                                 ": only Direct3D 11 and 12 are supported").c_str());
        }
        return;
    }
    g_other_api = 0;
    check_conflict(true, api == reshade::api::device_api::d3d12);       // then the pack is loaded in the background
}

void on_destroy_swapchain(reshade::api::swapchain* swapchain, bool resize)
{
    if (!supported(swapchain->get_device()->get_api())) return;
#ifdef VOLTA_FRAME_TRACE
    { std::lock_guard guard(trace.mutex); frame_probe::reset(); }
#endif
    g_session.on_swapchain_release(reinterpret_cast<IDXGISwapChain*>(swapchain->get_native()), resize);
    if (resize) return;
    AcquireSRWLockExclusive(&g_frames_lock);        // another swap chain may get the same address
    for (ChainFrame& frame : g_frames)
        if (frame.swapchain == swapchain->get_native()) frame = ChainFrame{};
    ReleaseSRWLockExclusive(&g_frames_lock);
}

// What the game declared its swap chain to hold. (A float back buffer is scRGB even if nothing was declared;
// the session sees to that.)
NrColorSpace color_space_of(reshade::api::swapchain* swapchain)
{
    switch (swapchain->get_color_space()) {
    case reshade::api::color_space::scrgb: return NR_COLOR_SCRGB;
    case reshade::api::color_space::hdr10_pq: return NR_COLOR_HDR10;
    case reshade::api::color_space::hdr10_hlg: return NR_COLOR_OTHER;
    default: return NR_COLOR_SDR;
    }
}

// The frame record of a swap chain; with `create`, the least recently used one is taken over for a new swap chain.
// Called with g_frames_lock held.
ChainFrame* frame_of(uint64_t swapchain, bool create)
{
    ChainFrame* oldest = &g_frames[0];
    for (ChainFrame& frame : g_frames) {
        if (frame.swapchain == swapchain) return &frame;
        if (frame.tick < oldest->tick) oldest = &frame;
    }
    if (!create) return nullptr;
    *oldest = ChainFrame{};
    oldest->swapchain = swapchain;
    return oldest;
}

// Tells the log where the pass runs, whenever that changes. (Only from the thread that presents.)
void note_place(int place)
{
    const int position = g_position;
    if (position == g_logged_position && place == g_logged_place) return;
    g_logged_position = position;
    g_logged_place = place;
    if (g_place_lines >= 24) return;        // something keeps switching: enough said
    g_place_lines++;
    const char* text = "DLSS 5 runs before the ReShade effects";
    if (place == kPlaceEffects) text = "DLSS 5 runs after the ReShade effects";
    else if (place == kPlaceMarker) text = "DLSS 5 runs at the place of the technique VoltaDLSS5 among the ReShade effects";
    else if (place == kPlaceEnd) text = "DLSS 5 ran at the end of a frame: what it was to come after was not rendered";
    else if (position == kAfterEffects) text = "DLSS 5 runs on the game's frame as it is: ReShade renders no effects it could come after";
    else if (position == kAtMarker) text = "DLSS 5 runs before the ReShade effects: the technique VoltaDLSS5 is not rendered";
    reshade::log::message(reshade::log::level::info, text);
}

// The pass in the middle of ReShade's work on a frame. What ReShade recorded up to here is handed to the queue
// first, so that it is in the picture; what ReShade records afterwards sees the result.
void process_in_runtime(reshade::api::effect_runtime* runtime, D3D12_RESOURCE_STATES state)
{
    reshade::api::command_queue* queue = runtime->get_command_queue();
    queue->flush_immediate_command_list();
    g_session.process(native_target(runtime, queue), state);
}

// `event_place`: the event that just happened (kPlaceEffects: the effects were rendered, kPlaceMarker: the marker
// technique was, kPlaceEnd: ReShade is done with the frame). Runs the pass if this is where the frame is to be
// processed. During the effects the back buffer is a render target, at the end it is ready to be presented.
void on_runtime_event(reshade::api::effect_runtime* runtime, int event_place)
{
    if (!supported(runtime->get_device()->get_api())) return;
    bool run = false;
    AcquireSRWLockExclusive(&g_frames_lock);
    // Effects that another add-on has rendered outside of the present call are not part of this bookkeeping.
    if (ChainFrame* frame = frame_of(runtime->get_native(), false); frame && frame->open) {
        if (event_place == kPlaceEffects) frame->effects = true;
        if (event_place == kPlaceMarker) frame->marker = true;
        if (event_place == kPlaceEnd) frame->open = false;
        const bool here = event_place == kPlaceEnd || (event_place == kPlaceEffects && g_position == kAfterEffects) ||
                          (event_place == kPlaceMarker && g_position == kAtMarker);
        if (here && frame->wanted && !frame->processed) {
            frame->processed = true;
            frame->place = event_place;
            run = true;
        }
    }
    ReleaseSRWLockExclusive(&g_frames_lock);
    if (!run) return;
    note_place(event_place);
    process_in_runtime(runtime, event_place == kPlaceEnd ? D3D12_RESOURCE_STATE_PRESENT : D3D12_RESOURCE_STATE_RENDER_TARGET);
}

// ReShade renders its effects into the immediate command list of its queue, which is what process_in_runtime
// hands over. Effects that an add-on has rendered into a command list of its own are executed whenever that
// add-on sees fit: nothing the pass could be placed after.
bool in_immediate_list(reshade::api::effect_runtime* runtime, reshade::api::command_list* list)
{
    return list && list == runtime->get_command_queue()->get_immediate_command_list();
}

void on_finish_effects(reshade::api::effect_runtime* runtime, reshade::api::command_list* list, reshade::api::resource_view, reshade::api::resource_view)
{
    if (in_immediate_list(runtime, list)) on_runtime_event(runtime, kPlaceEffects);
}

// After a technique was rendered.
void on_render_technique(reshade::api::effect_runtime* runtime, reshade::api::effect_technique technique, reshade::api::command_list* list,
                         reshade::api::resource_view, reshade::api::resource_view)
{
    if (is_marker(runtime, technique) && in_immediate_list(runtime, list)) on_runtime_event(runtime, kPlaceMarker);
}

void on_present(reshade::api::command_queue* queue, reshade::api::swapchain* swapchain, const reshade::api::rect*, const reshade::api::rect*,
                uint32_t, const reshade::api::rect*)
{
    reshade::api::device* device = swapchain->get_device();
    if (!supported(device->get_api())) return;
    check_conflict(false, device->get_api() == reshade::api::device_api::d3d12);
    // The keys are read in on_reshade_present. A swap chain that ReShade's runtime does not serve gets no such
    // call: then Windows is asked. (The hook listens to the same keys.)
    if (!g_conflict && GetTickCount64() - g_runtime_tick > 1000 && in_front(nullptr))
        poll_hotkeys([](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; });

    // ReShade builds its whole user interface every frame for as long as someone listens to reshade_overlay,
    // so that event is only taken while the statistics are shown. (Not from inside the overlay's own callbacks.)
    if (g_show_stats != g_stats_event) {
        g_stats_event = g_show_stats;
        if (g_stats_event) reshade::register_event<reshade::addon_event::reshade_overlay>(&on_overlay);
        else reshade::unregister_event<reshade::addon_event::reshade_overlay>(&on_overlay);
    }

    // the objects behind ReShade's proxies
    const NrTarget target = native_target(swapchain, queue);
#ifdef VOLTA_FRAME_TRACE
    if (trace.sweep) {
        // Opt-in, one-shot diagnostic sequence. Never persist these changes.
        constexpr int positions[] = {NR_BEFORE_FX,NR_AFTER_FX,NR_MARKER,NR_PRE,NR_POST,NR_AUTOPOS};
        const unsigned id = trace.serial.load();
        if (id >= 500 && id <= 1500 && (id - 500) % 200 == 0) {
            auto s = g_session.settings();
            g_position = s.position = positions[(id - 500) / 200];
            g_session.set_settings(s);
        }
    }
#endif
    const bool wanted = g_session.on_present(target, color_space_of(swapchain));
#ifdef VOLTA_FRAME_TRACE
    trace.event("Present", swapchain->get_native(), target.queue12, 0, int(wanted));
#endif

    // Process the frame here, or wait for the place among ReShade's effects that the frame before had?
    bool now = false;
    AcquireSRWLockExclusive(&g_frames_lock);
    ChainFrame* frame = frame_of(swapchain->get_native(), true);
    const bool complete = !frame->open;         // the frame before went all the way through ReShade's runtime
    const bool effects = complete && frame->effects, marker = complete && frame->marker;
    frame->open = true;
    frame->wanted = wanted;
    frame->processed = false;
    frame->effects = frame->marker = false;
    frame->tick = GetTickCount64();
    if (wanted && (g_position >= NR_PRE || g_position == kBeforeEffects || (g_position == kAfterEffects && !effects) || (g_position == kAtMarker && !marker))) {
        frame->processed = true;
        frame->place = kPlacePresent;
        now = true;
    }
    ReleaseSRWLockExclusive(&g_frames_lock);
    if (!now) return;
    g_session.process(target);
    if (g_session.using_present()) note_place(kPlacePresent);
}

// Once per frame from ReShade's runtime, after its effects and its overlay. The keyboard is read from the runtime:
// while ReShade's overlay is open, GetAsyncKeyState tells the whole process that nothing is pressed - and the panel
// in that overlay names these keys.
void on_reshade_present(reshade::api::effect_runtime* runtime)
{
    if (!supported(runtime->get_device()->get_api())) return;
    on_runtime_event(runtime, kPlaceEnd);       // a frame that waited for its place in vain is processed now
#ifdef VOLTA_FRAME_TRACE
    // ReShade may still be recording its overlay here. Submit it before the
    // diagnostic queue copy, otherwise both measurements exclude the UI.
    if (trace.pixels && trace.serial <= trace.limit && runtime->get_device()->get_api() == reshade::api::device_api::d3d12)
        runtime->get_command_queue()->flush_immediate_command_list();
    trace.event("End", runtime->get_native(), native_target(runtime, runtime->get_command_queue()).queue12, last_place(runtime));
    // Apply test changes where the hotkey takes effect, after this frame's
    // processing and before the game starts recording the next upscale.
    if (trace.toggles) {
        const unsigned id = trace.serial.load();
        const bool rapid = trace.toggles == 2;
        const bool off = rapid ? id >= 60 && id < 300 && id % 20 == 0 : id == 90 || id == 190;
        const bool on = rapid ? id >= 60 && id < 300 && id % 20 == 3 : id == 120 || id == 220;
        if (off || on) {
            auto settings = g_session.settings();
            settings.enabled = on;
            g_session.set_settings(settings);
        }
    }
#endif
    if (!in_front(static_cast<HWND>(runtime->get_hwnd()))) return;
    g_runtime_tick = GetTickCount64();
    if (g_conflict) return;                 // the hook listens to the same keys
    poll_hotkeys([runtime](int vk) { return runtime->is_key_down(static_cast<uint32_t>(vk)); });
}

}  // namespace

// ------------------------------------------------------------------------------------------------- entry points

// Called by ReShade after loading the add-on, outside of DllMain.
extern "C" __declspec(dllexport) bool AddonInit(HMODULE addon_module, HMODULE reshade_module)
{
    if (!reshade::register_addon(addon_module, reshade_module)) return false;
    g_reshade_module = reshade_module;
    g_registered = true;

    wchar_t path[MAX_PATH] = {};
    GetModuleFileNameW(addon_module, path, MAX_PATH);
    g_addon_dir = path;
    const size_t slash = g_addon_dir.find_last_of(L"\\/");
    g_addon_dir = slash == std::wstring::npos ? L"." : g_addon_dir.substr(0, slash);

    g_session.set_log(&session_log);
    load_config();

    reshade::register_event<reshade::addon_event::init_swapchain>(&on_init_swapchain);
    reshade::register_event<reshade::addon_event::execute_command_list>(&on_execute);
    reshade::register_event<reshade::addon_event::reset_command_list>(&on_list_reset);
    reshade::register_event<reshade::addon_event::destroy_command_list>(&on_list_reset);
    reshade::register_event<reshade::addon_event::destroy_swapchain>(&on_destroy_swapchain);
    reshade::register_event<reshade::addon_event::present>(&on_present);
    reshade::register_event<reshade::addon_event::reshade_finish_effects>(&on_finish_effects);
    reshade::register_event<reshade::addon_event::reshade_render_technique>(&on_render_technique);
    reshade::register_event<reshade::addon_event::reshade_present>(&on_reshade_present);
    reshade::register_overlay(kPanelTitle, &draw_panel);
    reshade::register_overlay(nullptr, &draw_addon_entry);
    return true;
}

// Called by ReShade before it frees the add-on (the last device of the game went away).
extern "C" __declspec(dllexport) void AddonUninit(HMODULE addon_module, HMODULE reshade_module)
{
    reshade::unregister_overlay(nullptr, &draw_addon_entry);
    reshade::unregister_overlay(kPanelTitle, &draw_panel);
    if (g_stats_event) reshade::unregister_event<reshade::addon_event::reshade_overlay>(&on_overlay);
    g_stats_event = false;
    reshade::unregister_event<reshade::addon_event::reshade_present>(&on_reshade_present);
    reshade::unregister_event<reshade::addon_event::reshade_render_technique>(&on_render_technique);
    reshade::unregister_event<reshade::addon_event::reshade_finish_effects>(&on_finish_effects);
    reshade::unregister_event<reshade::addon_event::present>(&on_present);
    reshade::unregister_event<reshade::addon_event::destroy_swapchain>(&on_destroy_swapchain);
    reshade::unregister_event<reshade::addon_event::init_swapchain>(&on_init_swapchain);
    reshade::unregister_event<reshade::addon_event::execute_command_list>(&on_execute);
    reshade::unregister_event<reshade::addon_event::reset_command_list>(&on_list_reset);
    reshade::unregister_event<reshade::addon_event::destroy_command_list>(&on_list_reset);
    // A terminating process has already lost its other threads and may hold the loader lock: leave D3D and CUDA alone.
    if (!RtlDllShutdownInProgress()) g_session.shutdown();
#ifdef VOLTA_FRAME_TRACE
    if (!RtlDllShutdownInProgress()) {
        std::lock_guard guard(trace.mutex);
        trace.close();
        frame_probe::reset();
        trace.serial = 0;
    }
#endif
    reshade::unregister_addon(addon_module, reshade_module);
    g_registered = false;
}

BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID)
{
    // A game that exits without destroying its device never has ReShade call AddonUninit. ReShade is then
    // told that the callbacks are gone, and nothing else is done here: no D3D, no CUDA, no waiting for threads.
    if (reason == DLL_PROCESS_DETACH && g_registered) {
        g_registered = false;
        reshade::unregister_addon(module, g_reshade_module);
    }
    return TRUE;
}
