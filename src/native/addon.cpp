// ReShade add-on for Volta DLSS 5 (volta-dlss5.addon64).
//
// Loaded by ReShade (the build with full add-on support) next to the game. The DLSS 5 pass runs in ReShade's
// `present` event, which D3D12 fires before ReShade renders its effects: filters are applied on top of the
// processed picture. The settings are a tab of ReShade's overlay ("Volta DLSS 5") and live in ReShade.ini,
// section [VOLTA-DLSS5].
//
// Hotkeys (Ctrl+Alt+..., while the game is the foreground window): F10 on/off, F11 split-screen compare,
// F7 statistics, F6 diagnostic dump.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include "hook_ipc.h"
#include "nr_session.h"
#include "reshade_shim.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" __declspec(dllexport) const char* NAME = "Volta DLSS 5";
extern "C" __declspec(dllexport) const char* DESCRIPTION =
    "DLSS 5 neural rendering on NVIDIA Volta (Tesla V100), applied before the ReShade effects. D3D12, SDR.";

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
int g_other_api = 0;                        // the API of a swap chain that is not D3D12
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
    return config_string(kSection, key, text) && !text.empty() ? std::atoi(text.c_str()) : fallback;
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

float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

NrSettings sanitized(NrSettings s)
{
    s.view = s.view < 0 || s.view > NR_VIEW_SPLIT ? NR_VIEW_RESULT : s.view;
    s.intensity = clamp01(s.intensity);
    s.tone = clamp01(s.tone);
    s.structure = clamp01(s.structure);
    s.style = s.style < 0 || s.style > 2 ? 0 : s.style;
    s.reuse = s.reuse < 0 || s.reuse > 2 ? 0 : s.reuse;
    s.temporal = s.temporal == VD_TEMPORAL_OFF ? VD_TEMPORAL_OFF : VD_TEMPORAL_ZERO;
    if (s.width <= 0 || s.height <= 0) s.width = s.height = 0;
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

void load_config()
{
    NrSettings s;
    s.enabled = config_int("Enabled", 1) != 0;
    s.view = config_int("View", NR_VIEW_RESULT);
    s.intensity = config_float("Intensity", 1.0f);
    s.tone = config_float("Tone", 1.0f);
    s.structure = config_float("Structure", 1.0f);
    s.style = config_int("Style", 0);
    s.width = config_int("Width", 0);
    s.height = config_int("Height", 0);
    s.max_height = config_int("MaxHeight", 1080);
    s.reuse = config_int("Reuse", 0);
    s.temporal = config_int("Temporal", VD_TEMPORAL_ZERO);
    s.fixed_noise = config_int("FixedNoise", 0) != 0;
    g_session.set_settings(sanitized(s));
    g_show_stats = config_int("ShowStats", 0) != 0;

    g_pack_path = find_pack();
    std::string text;
    g_dump_dir = g_addon_dir + L"\\volta-dlss5-dump";
    if (config_string(kSection, "DumpDir", text) && !text.empty()) {
        const std::wstring path = widen(text.c_str());
        g_dump_dir = is_absolute(path) ? path : g_addon_dir + L"\\" + path;
    }
    const int dump_frame = config_int("DumpFrame", -1);     // testing
    if (dump_frame >= 0) g_session.set_auto_dump(g_dump_dir, dump_frame);
    detect_language();
}

void save_settings(const NrSettings& s)
{
    save_int("Enabled", s.enabled ? 1 : 0);
    save_int("View", s.view);
    save_float("Intensity", s.intensity);
    save_float("Tone", s.tone);
    save_float("Structure", s.structure);
    save_int("Style", s.style);
    save_int("Width", s.width);
    save_int("Height", s.height);
    save_int("Reuse", s.reuse);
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
void check_conflict(bool now)
{
    const ULONGLONG tick = GetTickCount64();
    if (!now && tick - g_conflict_tick < 1000) return;
    g_conflict_tick = tick;
    const bool conflict = hook_is_active();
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
    case NR_IDLE: return g_other_api ? tr("Not a Direct3D 12 game", "不是 Direct3D 12 游戏") : tr("Waiting for the game", "等待游戏画面");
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

float em(float count) { return ImGui::GetFontSize() * count; }

// An explanation for the item drawn last, shown while the mouse rests on it.
void tip_for_item(const char* tip)
{
    if (tip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tip);
}

// The label of a row; the control follows on the same line.
void row_label(const char* label, const char* tip)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    tip_for_item(tip);
    ImGui::SameLine(em(9.0f), -1.0f);
}

// A row of mutually exclusive choices on one line.
bool choice_row(const char* label, const char* tip, int* value, const char* const* names, int count)
{
    bool changed = false;
    row_label(label, tip);
    ImGui::PushID(label);
    for (int i = 0; i < count; i++) {
        if (i > 0) ImGui::SameLine(0.0f, em(1.2f));
        if (ImGui::RadioButton(names[i], value, i)) changed = true;
        tip_for_item(tip);
    }
    ImGui::PopID();
    return changed;
}

bool slider_row(const char* label, const char* tip, const char* id, float* value)
{
    row_label(label, tip);
    ImGui::SetNextItemWidth(-1.0f);
    const bool changed = ImGui::SliderFloat(id, value, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    tip_for_item(tip);
    return changed;
}

// The state, the switch, and what is wrong if something is.
bool draw_header(const NrStatus& status, NrSettings& s)
{
    bool changed = false;
    const bool bad = status.state == NR_ENGINE_FAILED || status.state == NR_BRIDGE_FAILED;
    const bool good = status.state == NR_ACTIVE && s.enabled;
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(bad ? kRed : (good ? kGreen : kYellow), "%s", state_text(status, s.enabled));
    ImGui::SameLine(0.0f, em(1.5f));
    if (ImGui::Checkbox(tr("Enable DLSS 5  (Ctrl+Alt+F10)", "启用 DLSS 5  (Ctrl+Alt+F10)"), &s.enabled)) changed = true;

    switch (status.state) {
    case NR_IDLE:
        if (g_other_api)
            ImGui::TextWrapped(tr("This game renders with %s. The add-on only works in Direct3D 12 games.",
                                  "这个游戏使用 %s 渲染，本插件目前只支持 Direct3D 12 游戏。"),
                               api_name(g_other_api));
        break;
    case NR_ENGINE_FAILED:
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
        if (status.hdr) ImGui::TextWrapped("%s", tr("HDR output is not supported yet: switch HDR off in the game.", "暂不支持 HDR 输出：请在游戏里关闭 HDR。"));
        else ImGui::TextWrapped("%s", status.message.c_str());
        break;
    case NR_BRIDGE_FAILED:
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
void draw_panel(reshade::api::effect_runtime*)
{
    const ULONGLONG tick = GetTickCount64();
    if (tick - g_language_tick >= 1000) {       // ReShade's language can be changed in its settings
        g_language_tick = tick;
        detect_language();
    }
    ImGui::SetWindowSize(ImVec2(em(36.0f), em(34.0f)), ImGuiCond_FirstUseEver);     // where an older layout leaves it floating

    const NrStatus status = g_session.status();
    NrSettings s = g_session.settings();
    bool changed = draw_header(status, s);

    if (status.back_width) {
        ImGui::TextDisabled("D3D12  %ux%u  %s  %s  %s", status.back_width, status.back_height, format_name(status.back_format),
                            status.hdr ? "HDR" : "SDR", status.device.c_str());
    } else if (!status.device.empty()) {
        ImGui::TextDisabled("%s", status.device.c_str());
    }
    if (status.state == NR_ACTIVE && s.enabled && s.view != NR_VIEW_ORIGINAL && status.work_width) {
        ImGui::Text("NR %.1f ms", status.gpu_ms);
        ImGui::SameLine(0.0f, em(1.0f));
        ImGui::TextDisabled("%.0f fps  %dx%d  %s", status.fps, status.work_width, status.work_height,
                            tr("before the ReShade effects", "先于 ReShade 滤镜"));
    }

    ImGui::SeparatorText("Neural Rendering");
    {
        const char* const views[] = {"NR", tr("Original", "原始"), tr("Split", "分屏")};
        if (choice_row(tr("View", "视图"), tr("Split shows the game's own picture in the left half (Ctrl+Alt+F11).", "分屏：左半边是游戏原始画面 (Ctrl+Alt+F11)。"),
                       &s.view, views, 3))
            changed = true;
    }
    if (slider_row(tr("NR strength", "NR 强度"), tr("How much of the network's result is blended into the game's picture.", "网络输出混入游戏画面的比例。"),
                   "##intensity", &s.intensity))
        changed = true;
    {
        const char* const styles[] = {tr("Standard", "标准"), tr("Natural", "自然"), tr("Cinematic", "电影")};
        if (choice_row(tr("NR style", "NR 风格"), nullptr, &s.style, styles, 3)) changed = true;
    }
    {
        // processing resolution: one of the pack's that fit into the back buffer, or the largest of those
        char preview[48];
        if (s.width > 0) std::snprintf(preview, sizeof(preview), "%dx%d", s.width, s.height);
        else if (status.work_width > 0) std::snprintf(preview, sizeof(preview), "%s (%dx%d)", tr("Auto", "自动"), status.work_width, status.work_height);
        else std::snprintf(preview, sizeof(preview), "%s", tr("Auto", "自动"));
        row_label(tr("NR resolution", "NR 分辨率"), tr("The resolution the network runs at; its result is scaled to the game's. Lower is faster.",
                                                     "网络的运行分辨率，结果会放大到游戏分辨率。越低越快。"));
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
        const char* const cadence[] = {tr("Every frame", "每帧"), "1/2", "1/3"};
        if (choice_row(tr("Network runs", "网络运行"),
                       tr("1/2 and 1/3 apply the last result again on the frames in between: faster, slightly laggy lighting in fast motion.",
                          "1/2 与 1/3 在中间帧复用上一次的结果：更快，但快速转动镜头时光影略有滞后。"),
                       &s.reuse, cadence, 3))
            changed = true;
    }

    ImGui::SeparatorText(tr("Look", "外观"));
    if (slider_row(tr("NR local tone", "NR 局部色调"), nullptr, "##tone", &s.tone)) changed = true;
    if (slider_row(tr("NR structure", "NR 结构"), nullptr, "##structure", &s.structure)) changed = true;

    ImGui::SeparatorText(tr("Diagnostics", "诊断"));
    if (ImGui::Checkbox(tr("Statistics on screen  (Ctrl+Alt+F7)", "屏幕上显示性能统计  (Ctrl+Alt+F7)"), &g_show_stats)) changed = true;
    if (ImGui::Button(tr("Dump a frame  (Ctrl+Alt+F6)", "导出诊断帧  (Ctrl+Alt+F6)"), ImVec2(0.0f, 0.0f))) g_session.request_dump(g_dump_dir);
    ImGui::SameLine(0.0f, em(1.0f));
    if (ImGui::Button(tr("Restore defaults", "恢复默认设置"), ImVec2(0.0f, 0.0f))) {
        const NrSettings defaults;
        s.view = defaults.view;
        s.intensity = defaults.intensity;
        s.tone = defaults.tone;
        s.structure = defaults.structure;
        s.style = defaults.style;
        s.width = s.height = 0;
        s.reuse = defaults.reuse;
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
    const NrStatus status = g_session.status();
    NrSettings s = g_session.settings();
    if (draw_header(status, s)) {
        g_session.set_settings(s);
        save_settings(s);
    }
    ImGui::TextDisabled("%s", tr("All settings: the \"Volta DLSS 5\" tab of this overlay.", "全部设置在本界面的“Volta DLSS 5”标签页里。"));
}

// Statistics in the top left corner, drawn by ReShade after its effects (so no filter touches the text).
void on_overlay(reshade::api::effect_runtime*)
{
    if (!g_show_stats) return;
    const NrStatus status = g_session.status();
    const NrSettings s = g_session.settings();
    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_Always, ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.55f);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoDocking;
    if (ImGui::Begin("##volta-dlss5-stats", nullptr, flags)) {
        if (status.state == NR_ACTIVE && s.enabled && s.view != NR_VIEW_ORIGINAL && status.work_width) {
            char cadence[16] = "";
            if (s.reuse > 0) std::snprintf(cadence, sizeof(cadence), "  (1/%d)", s.reuse + 1);
            ImGui::Text("DLSS 5  %dx%d  %.0f fps  %.1f ms%s%s", status.work_width, status.work_height, status.fps, status.gpu_ms, cadence,
                        s.view == NR_VIEW_SPLIT ? "  SPLIT" : "");
        } else if (status.state == NR_ACTIVE) {
            ImGui::Text("DLSS 5 OFF  %.0f fps", status.fps);
        } else {
            ImGui::Text("DLSS 5: %s", state_text(status, s.enabled));
        }
    }
    ImGui::End();
}

// ------------------------------------------------------------------------------------------------- events

void on_init_swapchain(reshade::api::swapchain* swapchain, bool)
{
    const reshade::api::device_api api = swapchain->get_device()->get_api();
    if (api != reshade::api::device_api::d3d12) {
        if (g_other_api != int(api)) {
            g_other_api = int(api);
            reshade::log::message(reshade::log::level::warning, (std::string("this game renders with ") + api_name(g_other_api) +
                                                                 ": only Direct3D 12 is supported").c_str());
        }
        return;
    }
    g_other_api = 0;
    check_conflict(true);       // then the pack is loaded in the background
}

void on_destroy_swapchain(reshade::api::swapchain* swapchain, bool resize)
{
    if (swapchain->get_device()->get_api() != reshade::api::device_api::d3d12) return;
    g_session.on_swapchain_release(reinterpret_cast<IDXGISwapChain3*>(swapchain->get_native()), resize);
}

void on_present(reshade::api::command_queue* queue, reshade::api::swapchain* swapchain, const reshade::api::rect*, const reshade::api::rect*,
                uint32_t, const reshade::api::rect*)
{
    reshade::api::device* device = swapchain->get_device();
    if (device->get_api() != reshade::api::device_api::d3d12) return;
    check_conflict(false);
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

    const reshade::api::color_space space = swapchain->get_color_space();
    const bool hdr = space != reshade::api::color_space::srgb && space != reshade::api::color_space::unknown;
    // the objects behind ReShade's proxies
    g_session.on_present(reinterpret_cast<IDXGISwapChain3*>(swapchain->get_native()), reinterpret_cast<ID3D12Device*>(device->get_native()),
                         reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()), hdr);
}

// Once per frame from ReShade's runtime, after its effects and its overlay. The keyboard is read from the runtime:
// while ReShade's overlay is open, GetAsyncKeyState tells the whole process that nothing is pressed - and the panel
// in that overlay names these keys.
void on_reshade_present(reshade::api::effect_runtime* runtime)
{
    if (runtime->get_device()->get_api() != reshade::api::device_api::d3d12) return;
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
    reshade::register_event<reshade::addon_event::destroy_swapchain>(&on_destroy_swapchain);
    reshade::register_event<reshade::addon_event::present>(&on_present);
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
    reshade::unregister_event<reshade::addon_event::present>(&on_present);
    reshade::unregister_event<reshade::addon_event::destroy_swapchain>(&on_destroy_swapchain);
    reshade::unregister_event<reshade::addon_event::init_swapchain>(&on_init_swapchain);
    // A terminating process has already lost its other threads and may hold the loader lock: leave D3D and CUDA alone.
    if (!RtlDllShutdownInProgress()) g_session.shutdown();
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
