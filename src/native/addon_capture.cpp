// Test helper of test_addon.py, not part of the product: a second ReShade add-on (volta-test-capture.addon64)
// that writes the frame ReShade is about to present, with its effects and its overlay in it, to a file, and that
// can open ReShade's overlay on a given tab. This is how the tests see what really reaches the screen.
//
// ReShade.ini, [VOLTA-TEST]:
//   Dir=<folder>           where the captures go
//   Times=7,9.5            seconds after the first presented frame: capture_0, capture_1, ... Each is a .raw file
//                          (the words of the back buffer, row after row without padding) and a .txt ("width height")
//   Overlay=1              open ReShade's overlay one second in
//   Focus=Volta DLSS 5     the overlay window whose tab is brought to the front
#include "reshade_shim.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" __declspec(dllexport) const char* NAME = "Volta test capture";
extern "C" __declspec(dllexport) const char* DESCRIPTION = "Test helper of Volta DLSS 5: writes presented frames to files.";

namespace {

HMODULE g_reshade_module = nullptr;
bool g_registered = false;
std::wstring g_dir;
std::vector<double> g_times;
size_t g_next = 0;
bool g_overlay = false;
std::string g_focus;
ULONGLONG g_start = 0;
bool g_opened = false;
int g_focus_frames = 0;

// The parts of a value (ReShade splits it at the commas).
std::vector<std::string> config_parts(const char* key)
{
    char buffer[1024] = {};
    size_t size = sizeof(buffer) - 1;
    std::vector<std::string> parts;
    if (!reshade::get_config_value(nullptr, "VOLTA-TEST", key, buffer, &size) || size == 0 || size >= sizeof(buffer)) return parts;
    for (size_t begin = 0; begin < size;) {
        parts.emplace_back(buffer + begin);
        begin += parts.back().size() + 1;
    }
    return parts;
}

std::wstring widen(const std::string& text)
{
    const int n = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), int(text.size()), nullptr, 0);
    std::wstring out(size_t(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, text.c_str(), int(text.size()), out.data(), n);
    return out;
}

void capture(reshade::api::effect_runtime* runtime, size_t index)
{
    uint32_t width = 0, height = 0;
    runtime->get_screenshot_width_and_height(&width, &height);
    std::vector<unsigned char> pixels(size_t(width) * height * 8);      // room for a 16-bit format
    char message[96];
    if (!width || !height || !runtime->capture_screenshot(pixels.data())) {
        std::snprintf(message, sizeof(message), "capture %zu failed", index);
        reshade::log::message(reshade::log::level::error, message);
        return;
    }
    const std::wstring base = g_dir + L"\\capture_" + std::to_wstring(index);
    if (FILE* file = _wfopen((base + L".raw").c_str(), L"wb")) {
        std::fwrite(pixels.data(), 1, size_t(width) * height * 4, file);
        std::fclose(file);
    }
    if (FILE* file = _wfopen((base + L".txt").c_str(), L"w")) {
        std::fprintf(file, "%u %u\n", width, height);
        std::fclose(file);
    }
    std::snprintf(message, sizeof(message), "capture %zu written (%ux%u)", index, width, height);
    reshade::log::message(reshade::log::level::info, message);
}

// After ReShade's effects and overlay went into the back buffer, before the frame is presented.
void on_reshade_present(reshade::api::effect_runtime* runtime)
{
    const ULONGLONG now = GetTickCount64();
    if (!g_start) g_start = now;
    const double seconds = double(now - g_start) / 1000.0;
    if (g_overlay && !g_opened && seconds >= 1.0) {
        g_opened = true;
        runtime->open_overlay(true, reshade::api::input_source::keyboard);
    }
    if (g_next < g_times.size() && seconds >= g_times[g_next]) capture(runtime, g_next++);
}

// Inside ReShade's user interface frame, after its windows were submitted.
void on_overlay(reshade::api::effect_runtime*)
{
    if (!g_opened || g_focus.empty() || g_focus_frames >= 20) return;
    g_focus_frames++;
    ImGui::SetWindowFocus(g_focus.c_str());
}

}  // namespace

extern "C" __declspec(dllexport) bool AddonInit(HMODULE addon_module, HMODULE reshade_module)
{
    if (!reshade::register_addon(addon_module, reshade_module)) return false;
    g_reshade_module = reshade_module;
    g_registered = true;
    for (const std::string& part : config_parts("Dir")) g_dir = widen(part);
    for (const std::string& part : config_parts("Times")) g_times.push_back(std::atof(part.c_str()));
    for (const std::string& part : config_parts("Overlay")) g_overlay = std::atoi(part.c_str()) != 0;
    for (const std::string& part : config_parts("Focus")) g_focus = part;
    reshade::register_event<reshade::addon_event::reshade_present>(&on_reshade_present);
    if (g_overlay) reshade::register_event<reshade::addon_event::reshade_overlay>(&on_overlay);
    return true;
}

extern "C" __declspec(dllexport) void AddonUninit(HMODULE addon_module, HMODULE reshade_module)
{
    reshade::unregister_addon(addon_module, reshade_module);
    g_registered = false;
}

BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID)
{
    if (reason == DLL_PROCESS_DETACH && g_registered) {
        g_registered = false;
        reshade::unregister_addon(module, g_reshade_module);
    }
    return TRUE;
}
