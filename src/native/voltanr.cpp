// VoltaNR host: DLSS 5 (neural rendering) for a borderless or windowed game without touching the game process.
//
//   display adapter (D3D11)                           Tesla V100 (CUDA)
//   desktop duplication -> copy -> box downscale ---> prep -> network -> compose (delta)
//   composite (source + upsampled delta) <----------- R10G10B10A2 delta
//   click-through, capture-excluded topmost overlay
//
// The overlay follows the client area of a listed game while that game is the foreground window and hides
// otherwise. The next desktop frame is captured while the V100 still works on the current one.
//
// Hotkeys (Ctrl+Alt+...): F10 on/off, F11 split-screen compare, F8 next processing resolution, F7 statistics,
// F6 diagnostic dump, F9 quit.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <mmsystem.h>
#include <shellapi.h>
#include <tlhelp32.h>

#ifndef WS_EX_NOREDIRECTIONBITMAP
#define WS_EX_NOREDIRECTIONBITMAP 0x00200000L
#endif
#ifndef WDA_EXCLUDEFROMCAPTURE
#define WDA_EXCLUDEFROMCAPTURE 0x00000011
#endif

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "vdlss.h"

template <class T>
class Com {
public:
    Com() = default;
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;
    ~Com() { reset(); }
    void reset()
    {
        if (p_) p_->Release();
        p_ = nullptr;
    }
    T** put()
    {
        reset();
        return &p_;
    }
    T* get() const { return p_; }
    T* operator->() const { return p_; }
    explicit operator bool() const { return p_ != nullptr; }

private:
    T* p_ = nullptr;
};

static double now_ms()
{
    static LARGE_INTEGER frequency = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return double(t.QuadPart) * 1e3 / double(frequency.QuadPart);
}

static void sleep_until(double t)
{
    for (;;) {
        const double remaining = t - now_ms();
        if (remaining <= 0.1) return;
        if (remaining > 2.5) Sleep(DWORD(remaining - 1.5));
        else YieldProcessor();
    }
}

static bool failed(HRESULT hr, const char* what)
{
    if (SUCCEEDED(hr)) return false;
    std::fprintf(stderr, "%s failed: 0x%08lx\n", what, static_cast<unsigned long>(hr));
    return true;
}

struct Options {
    std::wstring pack;
    std::vector<std::wstring> games;    // executable names whose foreground window is processed
    bool any = false;                   // process a whole monitor, whatever it shows
    int monitor = 0;                    // for --any: 0 = primary
    int width = 0, height = 0;          // processing resolution (0: automatic)
    int max_height = 1080;              // automatic choice: largest plan not higher than this
    int temporal = VD_TEMPORAL_ZERO;
    float intensity = 1.0f;
    float style = 0.0f;                 // 0 = Standard, 1/128 = Natural, 2/128 = Cinematic
    float tone = 1.0f;
    float structure = 1.0f;
    bool fixed_noise = false;
    bool smooth = false;                // decoupled full-FPS overlay (reuses latest delta between V100 passes)
    bool elevate = false;               // relaunch elevated via UAC (for elevated games & realtime GPU priority)
    int sched = VD_SCHED_BLOCKING;
    int gpu_priority = 4;               // D3DKMT scheduling priority class (2 normal, 4 high, 5 realtime)
    bool serial = false;                // capture only after the previous frame is done (testing)
    long frames = 0;                    // exit after this many presented frames (0: run until quit)
    double seconds = 0;                 // exit after this much time (0: run until quit)
    double hold = 0;                    // keep the overlay up this long after the last frame (testing)
    std::wstring dump;                  // directory for raw dumps
    bool dump_last = false;             // dump the last frame of a --frames run (testing)
    bool start_enabled = true;
    bool split = false;
    bool show = true;                   // false: process but never show the overlay (testing)
    bool exclude = true;                // false: let screen captures see the overlay (testing)
    bool stats = false;                 // statistics on screen
};

static const char* kShaders = R"(
Texture2D t0 : register(t0);
Texture2D t1 : register(t1);
Texture2D t2 : register(t2);
SamplerState point_clamp : register(s0);
SamplerState linear_clamp : register(s1);
cbuffer Params : register(b0)
{
    float2 source_texel;
    float2 tap_step;
    float2 taps;
    float split;
    float enabled;
    float4 osd;
    float osd_alpha;
    float3 pad;
};

struct VsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

VsOut vs_main(uint id : SV_VertexID)
{
    VsOut o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}

// Bilinear-exact box downscale (1 tap for 2x2, 4 taps for 3x3/4x4, 9 taps for 6x6).
float4 ps_downscale(VsOut i) : SV_Target
{
    float3 sum = 0;
    int nx = (int)taps.x, ny = (int)taps.y;
    float2 step_uv = tap_step * source_texel;
    float2 origin = -0.5 * (taps - 1.0) * step_uv;
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++)
            sum += t0.SampleLevel(linear_clamp, i.uv + origin + float2(x, y) * step_uv, 0).rgb;
    return float4(sum / (taps.x * taps.y), 1);
}

// source + upsampled delta (R10G10B10A2: 512 = zero, 511 per unit), then the on-screen display
float4 ps_composite(VsOut i) : SV_Target
{
    float3 c = t0.SampleLevel(point_clamp, i.uv, 0).rgb;
    float3 d = t1.SampleLevel(linear_clamp, i.uv, 0).rgb * (1023.0 / 511.0) - (512.0 / 511.0);
    float on = enabled * step(split, i.uv.x);
    float3 result = saturate(c + d * on);
    if (split > 0 && abs(i.uv.x - split) < source_texel.x) result = float3(1, 1, 1);
    float2 p = i.pos.xy - osd.xy;
    if (osd_alpha > 0 && p.x >= 0 && p.y >= 0 && p.x < osd.z && p.y < osd.w) {
        float4 o = t2.Load(int3(int2(p), 0));
        result = lerp(result, o.rgb, o.a * osd_alpha);
    }
    return float4(result, 1);
}
)";

struct ShaderParams {
    float source_texel[2];
    float tap_step[2];
    float taps[2];
    float split;
    float enabled;
    float osd[4];
    float osd_alpha;
    float pad[3];
};

struct Osd {
    static constexpr int kWidth = 1280, kHeight = 64;
    HDC dc = nullptr;
    HBITMAP bitmap = nullptr;
    HFONT font = nullptr;
    uint32_t* bits = nullptr;
    int font_px = 0;
    int used_w = 0, used_h = 0;
    double until = 0;       // the text is shown until this time
};

struct Target {
    bool valid = false;
    HMONITOR monitor = nullptr;
    RECT rect{};            // client area in desktop coordinates, clipped to its monitor
    std::wstring exe;
};

struct App {
    Options opt;
    VdEngine* engine = nullptr;
    std::vector<std::pair<int, int>> plans;     // processing resolutions of the pack, largest first
    int plan = -1;                              // plan selected in the engine
    int plan_choice = -1;                       // the user's choice; -1: automatic

    HMONITOR monitor = nullptr;
    Com<IDXGIAdapter1> adapter;
    Com<IDXGIOutput1> output;
    Com<ID3D11Device> device;
    Com<ID3D11DeviceContext> ctx;
    Com<IDXGIOutputDuplication> duplication;
    Com<IDXGISwapChain1> swapchain;
    Com<ID3D11RenderTargetView> backbuffer_target;
    Com<ID3D11Texture2D> source[3], work, staging, delta, dump_staging, osd_texture;
    Com<ID3D11ShaderResourceView> source_view[3], delta_view, osd_view;
    Com<ID3D11RenderTargetView> work_target;
    Com<ID3D11VertexShader> vs;
    Com<ID3D11PixelShader> ps_downscale, ps_composite;
    Com<ID3D11SamplerState> point_sampler, linear_sampler;
    Com<ID3D11Buffer> constants;
    RECT desktop{};         // of the monitor
    RECT region{};          // captured and covered area, desktop coordinates
    int region_w = 0, region_h = 0;
    int work_w = 0, work_h = 0;
    HWND window = nullptr;
    bool tearing = false;
    bool visible = false;
    ShaderParams params{};
    Osd osd;
};

static LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
{
    return DefWindowProcW(hwnd, message, wparam, lparam);
}

// ---------------------------------------------------------------------------------------------- target window

// Name of the executable of a process, from a process snapshot (no handle to the process itself is opened).
static std::wstring exe_of_pid(DWORD pid)
{
    static DWORD cached_pid = 0;
    static std::wstring cached;
    if (pid == cached_pid) return cached;
    std::wstring name;
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot != INVALID_HANDLE_VALUE) {
        PROCESSENTRY32W entry{};
        entry.dwSize = sizeof(entry);
        if (Process32FirstW(snapshot, &entry)) {
            do {
                if (entry.th32ProcessID == pid) {
                    name = entry.szExeFile;
                    break;
                }
            } while (Process32NextW(snapshot, &entry));
        }
        CloseHandle(snapshot);
    }
    cached_pid = pid;
    cached = name;
    return name;
}

static Target find_target(const App& app)
{
    Target target;
    if (app.opt.any) {
        HMONITOR monitor = nullptr;
        if (app.opt.monitor <= 0) {
            monitor = MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
        } else {
            struct Find {
                int wanted, index;
                HMONITOR found;
            } find{app.opt.monitor, 0, nullptr};
            EnumDisplayMonitors(
                nullptr, nullptr,
                [](HMONITOR m, HDC, LPRECT, LPARAM p) -> BOOL {
                    auto* f = reinterpret_cast<Find*>(p);
                    if (f->index++ == f->wanted) {
                        f->found = m;
                        return FALSE;
                    }
                    return TRUE;
                },
                reinterpret_cast<LPARAM>(&find));
            monitor = find.found;
        }
        MONITORINFO info{};
        info.cbSize = sizeof(info);
        if (monitor && GetMonitorInfoW(monitor, &info)) {
            target.valid = true;
            target.monitor = monitor;
            target.rect = info.rcMonitor;
            target.exe = L"(monitor)";
        }
        return target;
    }
    const HWND foreground = GetForegroundWindow();
    if (!foreground || !IsWindowVisible(foreground) || IsIconic(foreground)) return target;
    DWORD pid = 0;
    GetWindowThreadProcessId(foreground, &pid);
    if (!pid || pid == GetCurrentProcessId()) return target;
    const std::wstring exe = exe_of_pid(pid);
    bool listed = false;
    for (const std::wstring& game : app.opt.games)
        if (_wcsicmp(game.c_str(), exe.c_str()) == 0) listed = true;
    if (!listed) return target;
    RECT client;
    POINT origin{0, 0};
    if (!GetClientRect(foreground, &client) || !ClientToScreen(foreground, &origin)) return target;
    const RECT rect{origin.x, origin.y, origin.x + client.right, origin.y + client.bottom};
    const HMONITOR monitor = MonitorFromWindow(foreground, MONITOR_DEFAULTTONEAREST);
    MONITORINFO info{};
    info.cbSize = sizeof(info);
    RECT clipped;
    if (!monitor || !GetMonitorInfoW(monitor, &info) || !IntersectRect(&clipped, &rect, &info.rcMonitor)) return target;
    if (clipped.right - clipped.left < 320 || clipped.bottom - clipped.top < 180) return target;
    target.valid = true;
    target.monitor = monitor;
    target.rect = clipped;
    target.exe = exe;
    return target;
}

// ------------------------------------------------------------------------------------------- display resources

static bool compile(const char* entry, const char* target, Com<ID3DBlob>& blob)
{
    Com<ID3DBlob> errors;
    const HRESULT hr = D3DCompile(kShaders, std::strlen(kShaders), "voltanr", nullptr, nullptr, entry, target,
                                  D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, blob.put(), errors.put());
    if (FAILED(hr)) {
        std::fprintf(stderr, "shader %s: %s\n", entry, errors ? static_cast<const char*>(errors->GetBufferPointer()) : "compile error");
        return false;
    }
    return true;
}

static void gfx_release_plan(App& app)
{
    app.work_target.reset();
    app.work.reset();
    app.staging.reset();
    app.delta_view.reset();
    app.delta.reset();
    app.work_w = app.work_h = 0;
}

static void gfx_release_region(App& app)
{
    for (int i = 0; i < 3; i++) {
        app.source_view[i].reset();
        app.source[i].reset();
    }
    app.dump_staging.reset();
    app.backbuffer_target.reset();
    app.region_w = app.region_h = 0;
}

static void gfx_shutdown(App& app)
{
    app.duplication.reset();
    gfx_release_plan(app);
    gfx_release_region(app);
    app.osd_view.reset();
    app.osd_texture.reset();
    app.swapchain.reset();
    app.constants.reset();
    app.point_sampler.reset();
    app.linear_sampler.reset();
    app.ps_downscale.reset();
    app.ps_composite.reset();
    app.vs.reset();
    if (app.ctx) {
        app.ctx->ClearState();
        app.ctx->Flush();
    }
    app.ctx.reset();
    app.device.reset();
    app.output.reset();
    app.adapter.reset();
    if (app.window) DestroyWindow(app.window);
    app.window = nullptr;
    app.visible = false;
    app.monitor = nullptr;
}

// Device, shaders and the overlay window on the adapter that drives `monitor`.
static bool gfx_init(App& app, HMONITOR monitor)
{
    gfx_shutdown(app);
    Com<IDXGIFactory1> factory;
    if (failed(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(factory.put())), "CreateDXGIFactory1")) return false;
    bool found = false;
    for (UINT a = 0; !found; a++) {
        Com<IDXGIAdapter1> adapter;
        if (factory->EnumAdapters1(a, adapter.put()) == DXGI_ERROR_NOT_FOUND) break;
        for (UINT o = 0;; o++) {
            Com<IDXGIOutput> output;
            if (adapter->EnumOutputs(o, output.put()) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_OUTPUT_DESC desc;
            output->GetDesc(&desc);
            if (!desc.AttachedToDesktop || desc.Monitor != monitor) continue;
            DXGI_ADAPTER_DESC1 adapter_desc;
            adapter->GetDesc1(&adapter_desc);
            app.desktop = desc.DesktopCoordinates;
            std::printf("display %ldx%ld on \"%ls\"\n", desc.DesktopCoordinates.right - desc.DesktopCoordinates.left,
                        desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top, adapter_desc.Description);
            if (desc.Rotation != DXGI_MODE_ROTATION_IDENTITY && desc.Rotation != DXGI_MODE_ROTATION_UNSPECIFIED)
                std::fprintf(stderr, "warning: rotated displays are not supported\n");
            if (failed(output->QueryInterface(__uuidof(IDXGIOutput1), reinterpret_cast<void**>(app.output.put())), "IDXGIOutput1")) return false;
            adapter->AddRef();
            *app.adapter.put() = adapter.get();
            found = true;
            break;
        }
    }
    if (!found) {
        std::fprintf(stderr, "no display adapter output for the monitor of the game\n");
        return false;
    }

    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    D3D_FEATURE_LEVEL level;
    if (failed(D3D11CreateDevice(app.adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 2,
                                 D3D11_SDK_VERSION, app.device.put(), &level, app.ctx.put()),
               "D3D11CreateDevice"))
        return false;
    Com<ID3DBlob> blob;
    if (!compile("vs_main", "vs_5_0", blob)) return false;
    if (failed(app.device->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, app.vs.put()), "CreateVertexShader")) return false;
    if (!compile("ps_downscale", "ps_5_0", blob)) return false;
    if (failed(app.device->CreatePixelShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, app.ps_downscale.put()), "CreatePixelShader")) return false;
    if (!compile("ps_composite", "ps_5_0", blob)) return false;
    if (failed(app.device->CreatePixelShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, app.ps_composite.put()), "CreatePixelShader")) return false;

    D3D11_SAMPLER_DESC sampler{};
    sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampler.MaxLOD = D3D11_FLOAT32_MAX;
    sampler.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    if (failed(app.device->CreateSamplerState(&sampler, app.point_sampler.put()), "CreateSamplerState")) return false;
    sampler.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    if (failed(app.device->CreateSamplerState(&sampler, app.linear_sampler.put()), "CreateSamplerState")) return false;

    D3D11_BUFFER_DESC buffer{};
    buffer.ByteWidth = sizeof(ShaderParams);
    buffer.Usage = D3D11_USAGE_DYNAMIC;
    buffer.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    buffer.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (failed(app.device->CreateBuffer(&buffer, nullptr, app.constants.put()), "CreateBuffer")) return false;

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = Osd::kWidth;
    desc.Height = Osd::kHeight;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.SampleDesc.Count = 1;
    desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (failed(app.device->CreateTexture2D(&desc, nullptr, app.osd_texture.put()), "CreateTexture2D osd")) return false;
    if (failed(app.device->CreateShaderResourceView(app.osd_texture.get(), nullptr, app.osd_view.put()), "osd view")) return false;

    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = window_proc;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.lpszClassName = L"VoltaNROverlay";
        RegisterClassExW(&wc);
        registered = true;
    }
    app.window = CreateWindowExW(WS_EX_NOREDIRECTIONBITMAP | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                                 L"VoltaNROverlay", L"VoltaNR", WS_POPUP, app.desktop.left, app.desktop.top, app.desktop.right - app.desktop.left,
                                 app.desktop.bottom - app.desktop.top, nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!app.window) {
        std::fprintf(stderr, "CreateWindowEx failed: %lu\n", GetLastError());
        return false;
    }
    SetLayeredWindowAttributes(app.window, 0, 255, LWA_ALPHA);
    if (app.opt.exclude && !SetWindowDisplayAffinity(app.window, WDA_EXCLUDEFROMCAPTURE)) {
        std::fprintf(stderr, "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed: %lu (Windows 10 2004 or later is required)\n", GetLastError());
        return false;
    }
    Com<IDXGIFactory5> factory5;
    BOOL allow = FALSE;
    app.tearing = SUCCEEDED(app.adapter->GetParent(__uuidof(IDXGIFactory5), reinterpret_cast<void**>(factory5.put()))) &&
                  SUCCEEDED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow, sizeof(allow))) && allow != FALSE;
    app.monitor = monitor;
    return true;
}

// Source textures and the swap chain for a captured area; moves the overlay window there.
static bool gfx_set_region(App& app, const RECT& rect)
{
    const int w = rect.right - rect.left, h = rect.bottom - rect.top;
    app.region = rect;
    if (w != app.region_w || h != app.region_h || !app.swapchain) {
        gfx_release_region(app);
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = UINT(w);
        desc.Height = UINT(h);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        for (int i = 0; i < 3; i++) {
            if (failed(app.device->CreateTexture2D(&desc, nullptr, app.source[i].put()), "CreateTexture2D source")) return false;
            if (failed(app.device->CreateShaderResourceView(app.source[i].get(), nullptr, app.source_view[i].put()), "source view")) return false;
        }
        const UINT flags = app.tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
        if (!app.swapchain) {
            Com<IDXGIFactory2> factory;
            if (failed(app.adapter->GetParent(__uuidof(IDXGIFactory2), reinterpret_cast<void**>(factory.put())), "IDXGIFactory2")) return false;
            DXGI_SWAP_CHAIN_DESC1 sd{};
            sd.Width = UINT(w);
            sd.Height = UINT(h);
            sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            sd.SampleDesc.Count = 1;
            sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            sd.BufferCount = 2;
            sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
            sd.Flags = flags;
            if (failed(factory->CreateSwapChainForHwnd(app.device.get(), app.window, &sd, nullptr, nullptr, app.swapchain.put()), "CreateSwapChainForHwnd"))
                return false;
            factory->MakeWindowAssociation(app.window, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);
        } else if (failed(app.swapchain->ResizeBuffers(0, UINT(w), UINT(h), DXGI_FORMAT_UNKNOWN, flags), "ResizeBuffers")) {
            return false;
        }
        Com<ID3D11Texture2D> backbuffer;
        if (failed(app.swapchain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(backbuffer.put())), "GetBuffer")) return false;
        if (failed(app.device->CreateRenderTargetView(backbuffer.get(), nullptr, app.backbuffer_target.put()), "backbuffer target")) return false;
        app.region_w = w;
        app.region_h = h;
    }
    SetWindowPos(app.window, HWND_TOPMOST, rect.left, rect.top, w, h, SWP_NOACTIVATE);
    return true;
}

// Selects a processing resolution in the engine and creates the textures of that size.
static bool gfx_set_plan(App& app, int index)
{
    const int w = app.plans[size_t(index)].first, h = app.plans[size_t(index)].second;
    if (index != app.plan) {
        if (vd_select(app.engine, w, h)) {
            std::fprintf(stderr, "runtime: %s\n", vd_last_error());
            return false;
        }
        app.plan = index;
    }
    if (w != app.work_w || h != app.work_h || !app.work) {
        gfx_release_plan(app);
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = UINT(w);
        desc.Height = UINT(h);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET;
        if (failed(app.device->CreateTexture2D(&desc, nullptr, app.work.put()), "CreateTexture2D work")) return false;
        if (failed(app.device->CreateRenderTargetView(app.work.get(), nullptr, app.work_target.put()), "work target")) return false;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (failed(app.device->CreateTexture2D(&desc, nullptr, app.staging.put()), "CreateTexture2D staging")) return false;
        desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (failed(app.device->CreateTexture2D(&desc, nullptr, app.delta.put()), "CreateTexture2D delta")) return false;
        if (failed(app.device->CreateShaderResourceView(app.delta.get(), nullptr, app.delta_view.put()), "delta view")) return false;
        app.work_w = w;
        app.work_h = h;
    }
    app.params.source_texel[0] = 1.0f / float(app.region_w);
    app.params.source_texel[1] = 1.0f / float(app.region_h);
    auto set_box_axis = [](float r, float& taps, float& step) {
        if (r <= 2.01f) {
            taps = 1.0f;
            step = 0.0f;
        } else if (r <= 4.01f) {
            taps = 2.0f;
            step = 2.0f * (r - 1.0f) / 3.0f;  // exact 3x3 at r=3 (+/-2/3), exact 4x4 at r=4 (+/-1.0)
        } else {
            taps = 3.0f;
            step = r / 3.0f;                  // exact 6x6 at r=6 (-2, 0, +2)
        }
    };
    set_box_axis(float(app.region_w) / float(w), app.params.taps[0], app.params.tap_step[0]);
    set_box_axis(float(app.region_h) / float(h), app.params.taps[1], app.params.tap_step[1]);
    return true;
}

// Largest processing resolution that is not larger than the captured area (or the user's choice).
static int choose_plan(const App& app, int region_w, int region_h)
{
    if (app.plan_choice >= 0) return app.plan_choice;
    const int limit = std::min(app.opt.max_height, region_h);
    for (size_t i = 0; i < app.plans.size(); i++)
        if (app.plans[i].second <= limit && app.plans[i].first <= region_w) return int(i);
    return int(app.plans.size()) - 1;
}

static void draw(App& app, ID3D11RenderTargetView* target, int width, int height, ID3D11PixelShader* ps, const ShaderParams& params,
                 ID3D11ShaderResourceView* v0, ID3D11ShaderResourceView* v1, ID3D11ShaderResourceView* v2)
{
    D3D11_MAPPED_SUBRESOURCE mapped;
    if (SUCCEEDED(app.ctx->Map(app.constants.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &params, sizeof(params));
        app.ctx->Unmap(app.constants.get(), 0);
    }
    D3D11_VIEWPORT viewport{0, 0, float(width), float(height), 0, 1};
    app.ctx->RSSetViewports(1, &viewport);
    app.ctx->OMSetRenderTargets(1, &target, nullptr);
    app.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    app.ctx->IASetInputLayout(nullptr);
    app.ctx->VSSetShader(app.vs.get(), nullptr, 0);
    app.ctx->PSSetShader(ps, nullptr, 0);
    ID3D11Buffer* constants = app.constants.get();
    app.ctx->PSSetConstantBuffers(0, 1, &constants);
    ID3D11SamplerState* samplers[2] = {app.point_sampler.get(), app.linear_sampler.get()};
    app.ctx->PSSetSamplers(0, 2, samplers);
    ID3D11ShaderResourceView* views[3] = {v0, v1, v2};
    app.ctx->PSSetShaderResources(0, 3, views);
    app.ctx->Draw(3, 0);
    ID3D11ShaderResourceView* none[3] = {nullptr, nullptr, nullptr};
    app.ctx->PSSetShaderResources(0, 3, none);
    ID3D11RenderTargetView* no_target = nullptr;
    app.ctx->OMSetRenderTargets(1, &no_target, nullptr);
}

// -------------------------------------------------------------------------------------------- on-screen display

static void osd_text(App& app, const std::wstring& text, double hold_ms)
{
    Osd& osd = app.osd;
    const int font_px = std::clamp(app.region_h / 60, 14, 44);
    if (!osd.dc) {
        osd.dc = CreateCompatibleDC(nullptr);
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(info.bmiHeader);
        info.bmiHeader.biWidth = Osd::kWidth;
        info.bmiHeader.biHeight = -Osd::kHeight;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;
        void* bits = nullptr;
        osd.bitmap = CreateDIBSection(osd.dc, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
        osd.bits = static_cast<uint32_t*>(bits);
        if (!osd.bitmap || !osd.bits) return;
        SelectObject(osd.dc, osd.bitmap);
        SetBkMode(osd.dc, TRANSPARENT);
        SetTextColor(osd.dc, RGB(255, 255, 255));
    }
    if (!osd.bits || !app.osd_texture) return;
    if (font_px != osd.font_px) {
        if (osd.font) DeleteObject(osd.font);
        osd.font = CreateFontW(-font_px, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                               ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        SelectObject(osd.dc, osd.font);
        osd.font_px = font_px;
    }
    std::memset(osd.bits, 0, size_t(Osd::kWidth) * Osd::kHeight * 4);
    const int pad = font_px / 2;
    RECT measure{0, 0, Osd::kWidth - 2 * pad, Osd::kHeight};
    DrawTextW(osd.dc, text.c_str(), -1, &measure, DT_SINGLELINE | DT_NOPREFIX | DT_CALCRECT);
    osd.used_w = std::min<int>(Osd::kWidth, int(measure.right) + 2 * pad);
    osd.used_h = std::min<int>(Osd::kHeight, font_px + pad + 4);
    RECT box{pad, 0, osd.used_w - pad, osd.used_h};
    DrawTextW(osd.dc, text.c_str(), -1, &box, DT_SINGLELINE | DT_NOPREFIX | DT_VCENTER | DT_LEFT);
    GdiFlush();
    for (int y = 0; y < osd.used_h; y++) {
        uint32_t* row = osd.bits + size_t(y) * Osd::kWidth;
        for (int x = 0; x < osd.used_w; x++) {
            const uint32_t coverage = row[x] & 0xFFu;                   // white text on black
            const uint32_t alpha = std::max<uint32_t>(coverage, 150u);  // dark plate behind the text
            row[x] = (alpha << 24) | (coverage << 16) | (coverage << 8) | coverage;
        }
    }
    app.ctx->UpdateSubresource(app.osd_texture.get(), 0, nullptr, osd.bits, Osd::kWidth * 4, 0);
    osd.until = now_ms() + hold_ms;
}

// ------------------------------------------------------------------------------------------------------ frames

static bool write_file(const std::wstring& path, const void* data, size_t bytes)
{
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, bytes, f) == bytes;
    std::fclose(f);
    return ok;
}

// Raw BGRA dump of a region-sized texture of the display device.
static void dump_texture(App& app, ID3D11Texture2D* texture, const std::wstring& path)
{
    if (!app.dump_staging) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = UINT(app.region_w);
        desc.Height = UINT(app.region_h);
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(app.device->CreateTexture2D(&desc, nullptr, app.dump_staging.put()))) return;
    }
    app.ctx->CopyResource(app.dump_staging.get(), texture);
    D3D11_MAPPED_SUBRESOURCE mapped;
    if (FAILED(app.ctx->Map(app.dump_staging.get(), 0, D3D11_MAP_READ, 0, &mapped))) return;
    std::vector<unsigned char> pixels(size_t(app.region_w) * size_t(app.region_h) * 4);
    for (int y = 0; y < app.region_h; y++)
        std::memcpy(pixels.data() + size_t(y) * app.region_w * 4, static_cast<const unsigned char*>(mapped.pData) + size_t(y) * mapped.RowPitch,
                    size_t(app.region_w) * 4);
    app.ctx->Unmap(app.dump_staging.get(), 0);
    write_file(path, pixels.data(), pixels.size());
}

// The frame that is being presented: its source, the composited result, the network input and its delta.
static void dump_frame(App& app, int slot, const std::vector<unsigned char>& work_copy, const std::wstring& directory)
{
    CreateDirectoryW(directory.c_str(), nullptr);
    Com<ID3D11Texture2D> backbuffer;
    if (FAILED(app.swapchain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(backbuffer.put())))) return;
    dump_texture(app, app.source[slot].get(), directory + L"\\source.bgra");
    dump_texture(app, backbuffer.get(), directory + L"\\result.bgra");
    const size_t bytes = size_t(app.work_w) * size_t(app.work_h) * 4;
    if (work_copy.size() == bytes) write_file(directory + L"\\work.bgra", work_copy.data(), bytes);
    write_file(directory + L"\\delta.r10", vd_output(app.engine), bytes);
    char meta[128];
    const int n = std::snprintf(meta, sizeof(meta), "%d %d %d %d\n", app.region_w, app.region_h, app.work_w, app.work_h);
    write_file(directory + L"\\meta.txt", meta, size_t(n));
    std::printf("dump written to %ls\n", directory.c_str());
}

// Downscales source[slot] on the display adapter and copies it into the V100 input buffer.
static bool downscale_to_v100(App& app, int slot, double& copy_ms)
{
    const double t0 = now_ms();
    draw(app, app.work_target.get(), app.work_w, app.work_h, app.ps_downscale.get(), app.params, app.source_view[slot].get(), nullptr, nullptr);
    app.ctx->CopyResource(app.staging.get(), app.work.get());
    D3D11_MAPPED_SUBRESOURCE mapped;
    if (failed(app.ctx->Map(app.staging.get(), 0, D3D11_MAP_READ, 0, &mapped), "Map staging")) {
        app.duplication.reset();
        return false;
    }
    const size_t row_bytes = size_t(app.work_w) * 4;
    auto* input = static_cast<unsigned char*>(vd_input(app.engine));
    for (int y = 0; y < app.work_h; y++)
        std::memcpy(input + size_t(y) * row_bytes, static_cast<const unsigned char*>(mapped.pData) + size_t(y) * mapped.RowPitch, row_bytes);
    app.ctx->Unmap(app.staging.get(), 0);
    copy_ms += now_ms() - t0;
    return true;
}

// 1: a new desktop frame is in source[slot] (and in vd_input when downscale=true); 0: nothing new; -1: lost.
static int capture(App& app, int slot, double timeout_ms, double& acquired_at, double& copy_ms, long& skipped, bool downscale = true)
{
    const double deadline = now_ms() + timeout_ms;
    Com<IDXGIResource> resource;
    DXGI_OUTDUPL_FRAME_INFO info{};
    for (;;) {
        const double remaining = deadline - now_ms();
        const HRESULT hr = app.duplication->AcquireNextFrame(remaining > 0 ? DWORD(remaining + 0.5) : 0, &info, resource.put());
        if (hr == DXGI_ERROR_WAIT_TIMEOUT) return 0;
        if (FAILED(hr)) {
            // mode change, secure desktop, fullscreen transition: the caller duplicates the output again
            if (hr != DXGI_ERROR_ACCESS_LOST) std::fprintf(stderr, "AcquireNextFrame failed: 0x%08lx\n", static_cast<unsigned long>(hr));
            app.duplication.reset();
            return -1;
        }
        if (info.LastPresentTime.QuadPart != 0) break;
        resource.reset();                   // pointer update only
        app.duplication->ReleaseFrame();
        if (deadline - now_ms() <= 0) return 0;
    }
    acquired_at = now_ms();
    if (info.AccumulatedFrames > 1) skipped += long(info.AccumulatedFrames) - 1;
    {
        Com<ID3D11Texture2D> frame;
        if (SUCCEEDED(resource->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(frame.put())))) {
            const D3D11_BOX box{UINT(app.region.left - app.desktop.left), UINT(app.region.top - app.desktop.top), 0,
                                UINT(app.region.right - app.desktop.left), UINT(app.region.bottom - app.desktop.top), 1};
            app.ctx->CopySubresourceRegion(app.source[slot].get(), 0, 0, 0, 0, frame.get(), 0, &box);
        }
    }
    resource.reset();
    app.duplication->ReleaseFrame();

    copy_ms = now_ms() - acquired_at;
    if (!downscale) return 1;
    return downscale_to_v100(app, slot, copy_ms) ? 1 : -1;
}

// Uploads the delta of the finished frame (when upload_delta=true) and composites it over source[slot].
static bool compose(App& app, int slot, bool split, bool show_osd, bool upload_delta = true)
{
    if (upload_delta) {
        D3D11_MAPPED_SUBRESOURCE mapped;
        if (failed(app.ctx->Map(app.delta.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped), "Map delta")) return false;
        const size_t row_bytes = size_t(app.work_w) * 4;
        const auto* output = static_cast<const unsigned char*>(vd_output(app.engine));
        for (int y = 0; y < app.work_h; y++)
            std::memcpy(static_cast<unsigned char*>(mapped.pData) + size_t(y) * mapped.RowPitch, output + size_t(y) * row_bytes, row_bytes);
        app.ctx->Unmap(app.delta.get(), 0);
    }

    ShaderParams params = app.params;
    params.split = split ? 0.5f : 0.0f;
    params.enabled = 1.0f;
    const float margin = float(std::max(app.osd.font_px, 8));
    params.osd[0] = margin;
    params.osd[1] = margin;
    params.osd[2] = float(app.osd.used_w);
    params.osd[3] = float(app.osd.used_h);
    params.osd_alpha = show_osd && app.osd.used_w > 0 ? 1.0f : 0.0f;
    draw(app, app.backbuffer_target.get(), app.region_w, app.region_h, app.ps_composite.get(), params, app.source_view[slot].get(),
         app.delta_view.get(), app.osd_view.get());
    return true;
}

static bool present(App& app)
{
    const HRESULT hr = app.swapchain->Present(0, app.tearing ? DXGI_PRESENT_ALLOW_TEARING : 0);
    if (failed(hr, "Present")) return false;
    app.ctx->Flush();
    if (!app.visible && app.opt.show) {
        ShowWindow(app.window, SW_SHOWNOACTIVATE);
        SetWindowPos(app.window, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
        app.visible = true;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------------- setup

static std::wstring exe_directory()
{
    wchar_t path[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, path, MAX_PATH);
    std::wstring s(path, n);
    const size_t slash = s.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"." : s.substr(0, slash);
}

static bool file_exists(const std::wstring& path)
{
    const DWORD attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

static void raise_priorities(int gpu_class)
{
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    if (gpu_class == 2) return;
    // GPU scheduling priority of this process: the game in the foreground would otherwise starve the network.
    if (HMODULE gdi = LoadLibraryW(L"gdi32.dll")) {
        typedef LONG(WINAPI * SetClass)(HANDLE, int);
        if (auto set_class = reinterpret_cast<SetClass>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTSetProcessSchedulingPriorityClass")))) {
            const LONG status = set_class(GetCurrentProcess(), gpu_class);
            if (status != 0) std::printf("GPU scheduling priority class %d was refused (0x%08lx)\n", gpu_class, static_cast<unsigned long>(status));
        }
    }
}

static bool is_elevated()
{
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    TOKEN_ELEVATION elev{};
    DWORD size = 0;
    const BOOL ok = GetTokenInformation(token, TokenElevation, &elev, sizeof(elev), &size);
    CloseHandle(token);
    return ok && elev.TokenIsElevated != 0;
}

static std::wstring quote_arg(const std::wstring& arg)
{
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    for (wchar_t c : arg) {
        if (c == L'"') out += L"\\\"";
        else out.push_back(c);
    }
    out.push_back(L'"');
    return out;
}

static bool relaunch_elevated(int argc, wchar_t** argv)
{
    wchar_t self[MAX_PATH] = {};
    if (!GetModuleFileNameW(nullptr, self, MAX_PATH)) return false;
    std::wstring params;
    for (int i = 1; i < argc; ++i) {
        if (_wcsicmp(argv[i], L"--elevate") == 0) continue;
        if (!params.empty()) params.push_back(L' ');
        params += quote_arg(argv[i]);
    }
    const std::wstring dir = exe_directory();
    SHELLEXECUTEINFOW sei{};
    sei.cbSize = sizeof(sei);
    sei.lpVerb = L"runas";
    sei.lpFile = self;
    sei.lpParameters = params.c_str();
    sei.lpDirectory = dir.c_str();
    sei.nShow = SW_SHOWNORMAL;
    return ShellExecuteExW(&sei) != FALSE;
}

static float parse_style(const wchar_t* v, int& style_idx)
{
    if (_wcsicmp(v, L"standard") == 0 || _wcsicmp(v, L"0") == 0) { style_idx = 0; return 0.0f; }
    if (_wcsicmp(v, L"natural") == 0 || _wcsicmp(v, L"1") == 0) { style_idx = 1; return 1.0f / 128.0f; }
    if (_wcsicmp(v, L"cinematic") == 0 || _wcsicmp(v, L"2") == 0) { style_idx = 2; return 2.0f / 128.0f; }
    style_idx = -1;
    return float(_wtof(v));
}

static const wchar_t* style_label(int idx)
{
    switch (idx) {
    case 0: return L"Standard";
    case 1: return L"Natural";
    case 2: return L"Cinematic";
    default: return L"Custom";
    }
}

static const char* kUsage =
    "usage: voltanr [options]\n"
    "  --pack file          model pack (default: vdlss_small.pack next to the program or in ..\\packs)\n"
    "  --game nte|sp|name   target preset (nte/sp) or exe name (repeatable; default: both games)\n"
    "  --any [--monitor n]  process a whole monitor instead, whatever it shows\n"
    "  --size WxH           processing resolution (default: the largest one of the pack up to --max-height)\n"
    "  --max-height n       limit of the automatic choice (default 1080)\n"
    "  --temporal zero|off  history without motion vectors (default) or independent frames\n"
    "  --style name|v       standard (default), natural, cinematic, or raw normalized float\n"
    "  --tone v             local tone strength (default 1.0)\n"
    "  --structure v        local structure strength (default 1.0)\n"
    "  --intensity v        0..1 (default 1)\n"
    "  --fixed-noise        the same noise pattern for every frame\n"
    "  --smooth | --reuse   decoupled full-FPS overlay (reuses latest delta between V100 passes)\n"
    "  --elevate            relaunch elevated via UAC (recommended for elevated launchers/games)\n"
    "  --stats              statistics on screen\n"
    "  --split              start in split-screen compare\n"
    "  --start-disabled     start switched off (Ctrl+Alt+F10 switches on)\n"
    "  --gpu-priority n     GPU scheduling class of this process: 2 normal, 4 high (default), 5 realtime\n"
    "  --spin               busy-wait for the GPU\n"
    "  testing: --serial --frames n --seconds s --hold s --dump dir --hidden --no-exclude\n";

static bool parse_options(int argc, wchar_t** argv, Options& opt, int& style_idx)
{
    for (int i = 1; i < argc; i++) {
        const std::wstring a = argv[i];
        auto value = [&]() -> const wchar_t* { return i + 1 < argc ? argv[++i] : L""; };
        if (a == L"--help" || a == L"-h") return false;
        else if (a == L"--pack") opt.pack = value();
        else if (a == L"--game") {
            const wchar_t* g = value();
            if (_wcsicmp(g, L"nte") == 0) {
                opt.games.push_back(L"HTGame.exe");
                opt.games.push_back(L"HT-Win64-Shipping.exe");
            } else if (_wcsicmp(g, L"sp") == 0) {
                opt.games.push_back(L"SilverPalaceClient-Win64-Shipping.exe");
            } else {
                opt.games.push_back(g);
            }
        } else if (a == L"--any") opt.any = true;
        else if (a == L"--monitor") opt.monitor = _wtoi(value());
        else if (a == L"--size") {
            if (swscanf(value(), L"%dx%d", &opt.width, &opt.height) != 2) return false;
        } else if (a == L"--max-height") opt.max_height = _wtoi(value());
        else if (a == L"--temporal") {
            const std::wstring v = value();
            opt.temporal = v == L"off" ? VD_TEMPORAL_OFF : VD_TEMPORAL_ZERO;
        } else if (a == L"--style") opt.style = parse_style(value(), style_idx);
        else if (a == L"--tone") opt.tone = float(_wtof(value()));
        else if (a == L"--structure") opt.structure = float(_wtof(value()));
        else if (a == L"--intensity") opt.intensity = float(_wtof(value()));
        else if (a == L"--fixed-noise") opt.fixed_noise = true;
        else if (a == L"--smooth" || a == L"--reuse") opt.smooth = true;
        else if (a == L"--elevate") opt.elevate = true;
        else if (a == L"--spin") opt.sched = VD_SCHED_SPIN;
        else if (a == L"--gpu-priority") opt.gpu_priority = _wtoi(value());
        else if (a == L"--serial") opt.serial = true;
        else if (a == L"--frames") opt.frames = _wtol(value());
        else if (a == L"--seconds") opt.seconds = _wtof(value());
        else if (a == L"--hold") opt.hold = _wtof(value());
        else if (a == L"--dump") {
            opt.dump = value();
            opt.dump_last = true;
        } else if (a == L"--start-disabled") opt.start_enabled = false;
        else if (a == L"--split") opt.split = true;
        else if (a == L"--stats") opt.stats = true;
        else if (a == L"--hidden") opt.show = false;
        else if (a == L"--no-exclude") opt.exclude = false;
        else {
            std::fprintf(stderr, "unknown option %ls\n", a.c_str());
            return false;
        }
    }
    return true;
}

int wmain(int argc, wchar_t** argv)
{
    App app;
    Options& opt = app.opt;
    int style_idx = 0;
    if (!parse_options(argc, argv, opt, style_idx)) {
        std::fputs(kUsage, stderr);
        return 2;
    }
    if (opt.elevate && !is_elevated()) {
        std::printf("requesting UAC elevation...\n");
        return relaunch_elevated(argc, argv) ? 0 : 1;
    }
    if (HMODULE user32 = GetModuleHandleW(L"user32.dll")) {
        typedef BOOL(WINAPI * SetContext)(HANDLE);
        if (auto set_context = reinterpret_cast<SetContext>(reinterpret_cast<void*>(GetProcAddress(user32, "SetProcessDpiAwarenessContext"))))
            set_context(reinterpret_cast<HANDLE>(static_cast<INT_PTR>(-4)));   // per-monitor aware v2
        else
            SetProcessDPIAware();
    }
    setvbuf(stdout, nullptr, _IONBF, 0);

    const HANDLE instance = CreateMutexW(nullptr, TRUE, L"Local\\VoltaNRHost");
    if (instance && GetLastError() == ERROR_ALREADY_EXISTS) {
        std::fprintf(stderr, "voltanr is already running\n");
        return 1;
    }
    if (opt.games.empty() && !opt.any)
        opt.games = {L"HTGame.exe", L"HT-Win64-Shipping.exe", L"SilverPalaceClient-Win64-Shipping.exe"};
    if (opt.pack.empty()) {
        const std::wstring here = exe_directory();
        opt.pack = here + L"\\vdlss_small.pack";
        if (!file_exists(opt.pack)) opt.pack = here + L"\\..\\packs\\vdlss_small.pack";
    }
    if (opt.dump.empty()) opt.dump = exe_directory() + L"\\dump";
    timeBeginPeriod(1);
    raise_priorities(opt.gpu_priority);

    if (vd_create(opt.pack.c_str(), -1, opt.sched, &app.engine)) {
        std::fprintf(stderr, "runtime: %s (%ls)\n", vd_last_error(), opt.pack.c_str());
        return 1;
    }
    for (int i = 0; i < vd_plan_count(app.engine); i++) {
        int w = 0, h = 0;
        vd_plan_size(app.engine, i, &w, &h);
        app.plans.emplace_back(w, h);
    }
    std::sort(app.plans.begin(), app.plans.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first > b.first; });
    if (app.plans.empty()) {
        std::fprintf(stderr, "the pack has no processing resolutions\n");
        return 1;
    }
    if (opt.width) {
        for (size_t i = 0; i < app.plans.size(); i++)
            if (app.plans[i].first == opt.width && app.plans[i].second == opt.height) app.plan_choice = int(i);
        if (app.plan_choice < 0) {
            std::fprintf(stderr, "the pack has no plan for %dx%d; available:", opt.width, opt.height);
            for (const auto& p : app.plans) std::fprintf(stderr, " %dx%d", p.first, p.second);
            std::fprintf(stderr, "\n");
            return 1;
        }
    }
    vd_set_param(app.engine, "intensity", opt.intensity);
    vd_set_param(app.engine, "style", opt.style);
    vd_set_param(app.engine, "tone", opt.tone);
    vd_set_param(app.engine, "structure", opt.structure);
    vd_set_param(app.engine, "fixed_noise", opt.fixed_noise ? 1.0f : 0.0f);
    std::printf("network on %s (elevated: %s, style: %ls, mode: %s); processing resolutions:",
                vd_device_name(app.engine), is_elevated() ? "yes" : "no", style_label(style_idx),
                opt.smooth ? "smooth" : "exact");
    for (const auto& p : app.plans) std::printf(" %dx%d", p.first, p.second);
    std::printf("\n");
    if (opt.any) {
        std::printf("processing monitor %d\n", opt.monitor);
    } else {
        std::printf("waiting for the foreground window of:");
        for (const std::wstring& game : opt.games) std::printf(" %ls", game.c_str());
        std::printf("\n");
        if (!is_elevated()) {
            std::printf("tip: if the game was launched by an elevated launcher, run voltanr with --elevate so topmost overlay & hotkeys work reliably.\n");
        }
    }

    const struct {
        int id;
        UINT key;
        const char* name;
    } hotkeys[] = {{1, VK_F10, "F10 on/off"}, {2, VK_F11, "F11 split"}, {3, VK_F9, "F9 quit"},
                   {4, VK_F8, "F8 resolution"}, {5, VK_F7, "F7 stats"}, {6, VK_F6, "F6 dump"},
                   {7, VK_F5, "F5 smooth/exact"}, {8, VK_F4, "F4 style"}};
    std::printf("Ctrl+Alt+");
    for (const auto& hotkey : hotkeys) {
        const bool ok = RegisterHotKey(nullptr, hotkey.id, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, hotkey.key) != 0;
        std::printf(" %s%s  ", hotkey.name, ok ? "" : " (taken)");
    }
    std::printf("\n");

    bool running = true, enabled = opt.start_enabled, split = opt.split, show_stats = opt.stats, smooth = opt.smooth;
    bool active = false, in_flight = false, have_next = false, reset = true, dump_request = false, delta_ready = false, have_live = false;
    int flight_src = 0, next_src = 0;
    uint64_t live_seq = 0, submitted_seq = 0;
    Target target;
    double t_submit = 0, est_net = 0, est_cap = 0, last_poll = -1e9;
    double acquired[3] = {0, 0, 0};
    std::vector<unsigned char> work_copy[2];     // network inputs, kept only while a dump is requested
    long presented = 0, dumps = 0;
    const double run_start = now_ms();
    double stat_start = run_start, osd_refresh = run_start;
    double sum_cap = 0, sum_net = 0, sum_present = 0, sum_latency = 0, last_fps = 0, last_net = 0;
    long stat_frames = 0, net_frames = 0, skipped = 0;

    auto drain = [&] {
        if (in_flight) vd_finish(app.engine);
        in_flight = false;
        have_next = false;
        delta_ready = false;
        have_live = false;
        live_seq = 0;
        submitted_seq = 0;
        reset = true;
    };
    auto submit = [&](int src) -> bool {
        if (vd_submit(app.engine, opt.temporal, VD_OUT_DELTA10, reset ? 1 : 0)) {
            std::fprintf(stderr, "runtime: %s\n", vd_last_error());
            return false;
        }
        reset = false;
        in_flight = true;
        have_next = false;
        flight_src = src;
        t_submit = now_ms();
        return true;
    };
    auto keep_work = [&](int slot) {     // the network input of a frame, kept only when a dump may follow
        if (!dump_request && !opt.dump_last) return;
        const auto* input = static_cast<const unsigned char*>(vd_input(app.engine));
        work_copy[slot].assign(input, input + size_t(app.work_w) * size_t(app.work_h) * 4);
    };
    auto status_text = [&]() -> std::wstring {
        wchar_t text[192];
        const wchar_t* sm = smooth ? L"  SMOOTH" : L"";
        if (last_fps > 0)
            swprintf(text, 192, L"DLSS 5  %dx%d  %ls  %.0f fps  %.1f ms%ls", app.work_w, app.work_h, style_label(style_idx), last_fps, last_net, sm);
        else
            swprintf(text, 192, L"DLSS 5 ON  %dx%d  %ls%ls", app.work_w, app.work_h, style_label(style_idx), sm);
        return text;
    };

    auto pump_messages = [&]() {
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            if (message.message == WM_QUIT) running = false;
            if (message.message == WM_HOTKEY) {
                switch (message.wParam) {
                case 1:
                    enabled = !enabled;
                    std::printf("%s\n", enabled ? "enabled" : "disabled");
                    break;
                case 2:
                    split = !split;
                    if (active) osd_text(app, split ? L"DLSS 5  Split Compare ON" : L"DLSS 5  Split Compare OFF", 2500.0);
                    break;
                case 3: running = false; break;
                case 4:
                    app.plan_choice = ((app.plan >= 0 ? app.plan : 0) + 1) % int(app.plans.size());
                    break;
                case 5: show_stats = !show_stats; break;
                case 6: dump_request = true; break;
                case 7:
                    drain();
                    smooth = !smooth;
                    std::printf("mode: %s\n", smooth ? "smooth (decoupled full-FPS)" : "exact (1:1)");
                    if (active) osd_text(app, smooth ? L"DLSS 5  Smooth Mode (Full FPS)" : L"DLSS 5  Exact Mode (1:1)", 2500.0);
                    break;
                case 8:
                    style_idx = (style_idx < 0) ? 0 : ((style_idx + 1) % 3);
                    opt.style = float(style_idx) / 128.0f;
                    vd_set_param(app.engine, "style", opt.style);
                    reset = true;
                    std::printf("style: %ls (%.6f)\n", style_label(style_idx), double(opt.style));
                    if (active) osd_text(app, status_text(), 3000.0);
                    break;
                }
            }
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    };

    while (running) {
        pump_messages();
        if (!running) break;
        double now = now_ms();
        if (opt.seconds > 0 && now - run_start > opt.seconds * 1000.0) break;

        if (!active || now - last_poll >= 100.0) {
            target = find_target(app);
            last_poll = now;
            if (active && app.visible && target.valid) {
                SetWindowPos(app.window, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
            }
        }
        if (!enabled || !target.valid) {
            if (active) {
                drain();
                if (app.visible) ShowWindow(app.window, SW_HIDE);
                app.visible = false;
                app.duplication.reset();
                active = false;
                std::printf("idle\n");
            }
            MsgWaitForMultipleObjects(0, nullptr, FALSE, 100, QS_ALLINPUT);
            continue;
        }
        const int wanted_plan = choose_plan(app, target.rect.right - target.rect.left, target.rect.bottom - target.rect.top);
        if (!active || target.monitor != app.monitor || !EqualRect(&target.rect, &app.region) || wanted_plan != app.plan || !app.work) {
            drain();
            if ((target.monitor != app.monitor || !app.device) && !gfx_init(app, target.monitor)) {
                gfx_shutdown(app);
                Sleep(1000);
                continue;
            }
            if (!gfx_set_region(app, target.rect) || !gfx_set_plan(app, wanted_plan)) {
                gfx_shutdown(app);
                app.plan_choice = -1;
                Sleep(1000);
                continue;
            }
            active = true;
            last_fps = 0;
            const double aspect = double(app.region_w) * app.work_h / (double(app.region_h) * app.work_w);
            std::printf("active: %ls, area %dx%d at (%ld,%ld), processing %dx%d%s\n", target.exe.c_str(), app.region_w, app.region_h,
                        app.region.left, app.region.top, app.work_w, app.work_h,
                        std::fabs(aspect - 1.0) > 0.03 ? " (aspect ratio differs from the processing resolution)" : "");
            osd_text(app, status_text(), 4000.0);
        }
        if (!app.duplication) {
            if (FAILED(app.output->DuplicateOutput(app.device.get(), app.duplication.put()))) {
                app.duplication.reset();
                Sleep(250);
                continue;
            }
            drain();
        }

        auto maybe_log_stats = [&](double t_now) {
            if (t_now - stat_start < 2000.0) return;
            const double span = t_now - stat_start;
            last_fps = stat_frames * 1000.0 / span;
            last_net = net_frames > 0 ? sum_net / net_frames : est_net;
            const double net_fps = net_frames * 1000.0 / span;
            if (smooth)
                std::printf("%5.1f fps (net %5.1f fps) | capture %5.2f ms | network %5.2f ms | present %5.2f ms | capture-to-present %5.1f ms | skipped desktop frames %ld\n",
                            last_fps, net_fps, net_frames > 0 ? sum_cap / net_frames : 0.0, last_net,
                            stat_frames > 0 ? sum_present / stat_frames : 0.0, stat_frames > 0 ? sum_latency / stat_frames : 0.0, skipped);
            else
                std::printf("%5.1f fps | capture %5.2f ms | network %5.2f ms | present %5.2f ms | capture-to-present %5.1f ms | skipped desktop frames %ld\n",
                            last_fps, net_frames > 0 ? sum_cap / net_frames : 0.0, last_net,
                            stat_frames > 0 ? sum_present / stat_frames : 0.0, stat_frames > 0 ? sum_latency / stat_frames : 0.0, skipped);
            stat_start = t_now;
            sum_cap = sum_net = sum_present = sum_latency = 0;
            stat_frames = 0;
            net_frames = 0;
            skipped = 0;
        };

        long new_skipped = 0;
        double copy_ms = 0;

        // Smooth decoupled mode: strictly monotonic latest-frame presentation with asynchronous V100 delta updates.
        if (smooth && !opt.serial) {
            auto present_live_frame = [&](bool upload_delta, bool count_desktop_frame, double t_ref) -> bool {
                const double t0 = now_ms();
                if (show_stats && t0 - osd_refresh >= 500.0 && last_fps > 0) {
                    osd_text(app, status_text(), 1e12);
                    osd_refresh = t0;
                }
                const bool osd_visible = show_stats || t0 < app.osd.until;
                if (!compose(app, 2, split, osd_visible, upload_delta)) return false;
                if (upload_delta) delta_ready = true;
                presented++;
                const bool last = opt.frames && presented >= opt.frames;
                if (upload_delta && dump_request && !work_copy[0].empty()) {
                    wchar_t suffix[32];
                    swprintf(suffix, 32, L"\\frame%03ld", dumps++);
                    CreateDirectoryW(opt.dump.c_str(), nullptr);
                    dump_frame(app, 2, work_copy[0], opt.dump + suffix);
                    dump_request = false;
                    work_copy[0].clear();
                }
                if (last && opt.dump_last) dump_frame(app, 2, work_copy[0], opt.dump);
                if (!present(app)) return false;
                const double t1 = now_ms();
                if (count_desktop_frame) {
                    stat_frames++;
                    sum_present += t1 - t_ref;
                    sum_latency += t1 - acquired[2];
                }
                skipped += new_skipped;
                new_skipped = 0;
                maybe_log_stats(t1);
                if (last) running = false;
                return true;
            };
            auto submit_live_frame = [&]() -> bool {
                double ds_ms = 0;
                if (!downscale_to_v100(app, 2, ds_ms)) return true; // duplication lost -> caller re-acquires
                est_cap = est_cap > 0 ? 0.8 * est_cap + 0.2 * ds_ms : ds_ms;
                sum_cap += ds_ms;
                keep_work(0);
                if (!submit(2)) return false;
                submitted_seq = live_seq;
                return true;
            };

            if (in_flight && vd_poll(app.engine) != 0) {
                if (vd_finish(app.engine)) {
                    std::fprintf(stderr, "runtime: %s\n", vd_last_error());
                    break;
                }
                const double t_done = now_ms();
                const double net_ms = vd_gpu_ms(app.engine);
                est_net = est_net > 0 ? 0.7 * est_net + 0.3 * net_ms : net_ms;
                sum_net += net_ms;
                net_frames++;
                in_flight = false;

                double poll_copy = 0;
                const int got_now = app.duplication ? capture(app, 2, 0.0, acquired[2], poll_copy, new_skipped, false) : 0;
                if (got_now > 0) {
                    have_live = true;
                    live_seq++;
                }
                const bool count_frame = (got_now > 0) || !delta_ready;
                if (have_live && !present_live_frame(true, count_frame, t_done)) break;
                if (!running) break;
                if (have_live && live_seq > submitted_seq && app.duplication) {
                    if (!submit_live_frame()) break;
                }
                continue;
            }
            if (!in_flight) {
                if (have_live && live_seq > submitted_seq) {
                    if (!submit_live_frame()) break;
                    continue;
                }
                double live_copy = 0;
                const int got = capture(app, 2, 16.0, acquired[2], live_copy, new_skipped, false);
                if (got <= 0) {
                    maybe_log_stats(now_ms());
                    continue;
                }
                have_live = true;
                live_seq++;
                if (delta_ready) {
                    if (!present_live_frame(false, true, now_ms())) break;
                    if (!running) break;
                }
                if (app.duplication && !submit_live_frame()) break;
                continue;
            }
            // V100 is busy: immediately present any new desktop frame onto the latest delta.
            double live_copy = 0;
            const int got = capture(app, 2, 1.0, acquired[2], live_copy, new_skipped, false);
            if (got > 0) {
                have_live = true;
                live_seq++;
                if (delta_ready) {
                    if (!present_live_frame(false, true, now_ms())) break;
                }
            }
            continue;
        }

        // Exact 1:1 mode: every presented frame is composited with its own V100 delta.
        if (!in_flight) {
            if (!have_next) {
                next_src = 0;
                const int got = capture(app, next_src, 50.0, acquired[next_src], copy_ms, new_skipped, true);
                if (got <= 0) continue;
                have_next = true;
                est_cap = est_cap > 0 ? 0.8 * est_cap + 0.2 * copy_ms : copy_ms;
                sum_cap += copy_ms;
                keep_work(next_src);
            }
            if (!submit(next_src)) break;
            if (!opt.serial) continue;
        }

        if (!opt.serial && !have_next && app.duplication) {
            // Exact 1:1 mode: fetch the next frame just in time for when the V100 finishes the current one.
            sleep_until(t_submit + est_net - est_cap - 1.0);
            next_src = flight_src ^ 1;
            const double timeout = std::clamp(t_submit + est_net + 2.0 - now_ms(), 1.0, 100.0);
            const int got = capture(app, next_src, timeout, acquired[next_src], copy_ms, new_skipped, true);
            if (got > 0) {
                have_next = true;
                est_cap = 0.8 * est_cap + 0.2 * copy_ms;
                sum_cap += copy_ms;
                keep_work(next_src);
            }
        }
        if (vd_finish(app.engine)) {
            std::fprintf(stderr, "runtime: %s\n", vd_last_error());
            break;
        }
        const double t_done = now_ms();
        const double net_ms = vd_gpu_ms(app.engine);
        est_net = est_net > 0 ? 0.7 * est_net + 0.3 * net_ms : net_ms;
        const int done_src = flight_src;
        in_flight = false;
        if (have_next && !submit(next_src)) break;

        now = now_ms();
        if (show_stats && now - osd_refresh >= 500.0 && last_fps > 0) {
            osd_text(app, status_text(), 1e12);
            osd_refresh = now;
        }
        const bool osd_visible = show_stats || now < app.osd.until;
        if (!compose(app, done_src, split, osd_visible, true)) break;
        delta_ready = true;
        presented++;
        const bool last = opt.frames && presented >= opt.frames;
        if (dump_request && !work_copy[done_src].empty()) {
            wchar_t suffix[32];
            swprintf(suffix, 32, L"\\frame%03ld", dumps++);
            CreateDirectoryW(opt.dump.c_str(), nullptr);
            dump_frame(app, done_src, work_copy[done_src], opt.dump + suffix);
            dump_request = false;
            work_copy[0].clear();
            work_copy[1].clear();
        }
        if (last && opt.dump_last) dump_frame(app, done_src, work_copy[done_src], opt.dump);
        if (!present(app)) break;
        const double t_presented = now_ms();

        sum_net += net_ms;
        net_frames++;
        sum_present += t_presented - t_done;
        sum_latency += t_presented - acquired[done_src];
        skipped += new_skipped;
        stat_frames++;
        maybe_log_stats(t_presented);
        if (last) running = false;
    }

    if (stat_frames)
        std::printf("last interval: %ld frames | capture %5.2f ms | network %5.2f ms | present %5.2f ms | capture-to-present %5.1f ms\n", stat_frames,
                    net_frames > 0 ? sum_cap / net_frames : 0.0, net_frames > 0 ? sum_net / net_frames : est_net, sum_present / stat_frames, sum_latency / stat_frames);
    drain();
    if (opt.hold > 0 && app.window) {
        const double until = now_ms() + opt.hold * 1000.0;
        while (now_ms() < until) {
            MSG message;
            while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&message);
            Sleep(20);
        }
    }
    gfx_shutdown(app);
    vd_destroy(app.engine);
    timeEndPeriod(1);
    return 0;
}
