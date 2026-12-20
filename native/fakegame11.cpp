// D3D11 ReShade test game. The colour patterns, timing and command line match fakegame12 without --inline.
// Place ReShade64.dll as dxgi.dll next to this executable. The add-on's DumpDir captures the processed frame.
// --dump <different folder> [--dump-frame n] saves only the game's own frame just before Present (zero-based).
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "vdlss.h"      // format and transfer numbers in meta.txt

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

static const char* kShader = R"(
Texture2D image : register(t0);
SamplerState wrap_linear : register(s0);
cbuffer Params : register(b0) { float2 offset; float2 scale; float load; float mode; float paper; float pad; };  // mode: 0 SDR, 1 HDR10, 2 scRGB
struct VsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VsOut vs_main(uint id : SV_VertexID)
{
    VsOut o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float4 ps_main(VsOut i) : SV_Target
{
    float2 uv = i.uv * scale + offset;
    float3 c = image.SampleLevel(wrap_linear, uv, 0).rgb;
    float3 burn = 0;
    int n = (int)load;
    for (int k = 0; k < n; k++) burn += image.SampleLevel(wrap_linear, uv + float2(k * 0.00037, k * 0.00011), 0).rgb;
    c += burn * 1e-9;
    if (mode < 0.5) return float4(c, 1);

    // HDR: linear light with the picture's white at 1.0
    float3 light = lerp(c / 12.92, pow((c + 0.055) / 1.055, 2.4), step(0.04045, c));
    // what is bright in the picture becomes a highlight, up to six times white
    float peak = max(light.r, max(light.g, light.b));
    light *= 1.0 + 5.0 * smoothstep(0.5, 1.0, peak);
    // a band across the screen with colours that BT.709 does not hold: the brightness of the picture in the three
    // BT.2020 primaries, a third of the width each (as BT.709 coordinates, where they have negative components)
    float band = smoothstep(0.30, 0.34, i.uv.y) * (1.0 - smoothstep(0.62, 0.66, i.uv.y));
    float luma = dot(light, float3(0.2126, 0.7152, 0.0722));
    float3 primary = i.uv.x < 1.0 / 3.0 ? float3(1.6604910, -0.1245505, -0.0181508)
                   : i.uv.x < 2.0 / 3.0 ? float3(-0.5876411, 1.1328999, -0.1005789) : float3(-0.0728499, -0.0083494, 1.1187297);
    light = lerp(light, luma * primary, band);
    if (mode > 1.5) return float4(light * (paper / 80.0), 1);      // scRGB: 1.0 = 80 nits, negative values are colours outside BT.709
    float3 wide = float3(dot(light, float3(0.6274040, 0.3292820, 0.0433136)), dot(light, float3(0.0690970, 0.9195400, 0.0113612)),
                         dot(light, float3(0.0163916, 0.0880132, 0.8955950)));
    float3 y = pow(saturate(wide * (paper / 10000.0)), 0.1593017578125);
    return float4(pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375), 1);
}
)";

static bool g_quit = false;

static LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
{
    if (message == WM_DESTROY || message == WM_LBUTTONDOWN || (message == WM_KEYDOWN && wparam == VK_ESCAPE)) {
        g_quit = true;
        return 0;
    }
    return DefWindowProcW(hwnd, message, wparam, lparam);
}

static double now_s()
{
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return double(t.QuadPart) / double(f.QuadPart);
}

static bool check(HRESULT hr, const char* what)
{
    if (SUCCEEDED(hr)) return true;
    std::fprintf(stderr, "%s failed: 0x%08lx\n", what, static_cast<unsigned long>(hr));
    return false;
}

static bool dump_source(const std::wstring& dir, ID3D11Device* device, ID3D11DeviceContext* ctx, ID3D11Texture2D* source,
                        int transfer, double white)
{
    D3D11_TEXTURE2D_DESC td{};
    source->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = td.MiscFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    if (!check(device->CreateTexture2D(&td, nullptr, &staging), "source readback texture")) return false;
    ctx->CopyResource(staging.Get(), source);
    const int format = td.Format == DXGI_FORMAT_B8G8R8A8_UNORM ? VD_FORMAT_BGRA8 :
                       td.Format == DXGI_FORMAT_R8G8B8A8_UNORM ? VD_FORMAT_RGBA8 :
                       td.Format == DXGI_FORMAT_R10G10B10A2_UNORM ? VD_FORMAT_RGB10A2 : VD_FORMAT_RGBA16F;
    const UINT pitch = td.Width * (format == VD_FORMAT_RGBA16F ? 8 : 4);
    if (!CreateDirectoryW(dir.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) return false;
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (!check(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped), "Map source readback")) return false;
    FILE* raw = _wfopen((dir + L"\\source.raw").c_str(), L"wb");
    bool ok = raw != nullptr;
    for (UINT y = 0; ok && y < td.Height; y++)
        ok = std::fwrite(static_cast<const unsigned char*>(mapped.pData) + size_t(y) * mapped.RowPitch, 1, pitch, raw) == pitch;
    ctx->Unmap(staging.Get(), 0);
    if (raw && std::fclose(raw) != 0) ok = false;
    if (!ok) return false;
    FILE* meta = _wfopen((dir + L"\\meta.txt").c_str(), L"w");
    if (!meta) return false;
    ok = std::fprintf(meta, "%u %u %u %d 0 0 -1 %d %d\n", td.Width, td.Height, pitch, format, transfer, int(white * 1000 + 0.5)) > 0;
    return std::fclose(meta) == 0 && ok;
}

int wmain(int argc, wchar_t** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: fakegame11 <image.bgra> <width> <height> [--adapter nvidia|amd|default] [--seconds n] [--fps n] [--speed px/s]\n"
                             "                  [--load taps] [--format bgra8|rgba8|rgb10|rgba16f] [--window WxH] [--vsync]\n"
                             "                  [--hdr] [--paper-white nits] [--hdr-late seconds] [--resize WxH@seconds] [--teardown]\n"
                             "                  [--dump dir] [--dump-frame n] [--foreground]\n");
        return 2;
    }
    const int image_w = _wtoi(argv[2]), image_h = _wtoi(argv[3]);
    if (image_w < 1 || image_h < 1 || image_w > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION || image_h > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION)
        return 2;
    std::wstring adapter_name = L"nvidia", format_name = L"rgb10", dump_dir;
    double seconds = 10, fps_cap = 0, speed = 120, load = 0, paper_white = 203, hdr_late = 0;
    int window_w = 0, window_h = 0, resize_w = 0, resize_h = 0;
    long dump_frame = 60;
    bool vsync = false, hdr = false, teardown = false, foreground = false;
    double resize_at = 0;
    for (int i = 4; i < argc; i++) {
        const std::wstring a = argv[i];
        const bool more = i + 1 < argc;
        if (a == L"--adapter" && more) adapter_name = argv[++i];
        else if (a == L"--seconds" && more) seconds = _wtof(argv[++i]);
        else if (a == L"--fps" && more) fps_cap = _wtof(argv[++i]);
        else if (a == L"--speed" && more) speed = _wtof(argv[++i]);
        else if (a == L"--load" && more) load = _wtof(argv[++i]);
        else if (a == L"--format" && more) format_name = argv[++i];
        else if (a == L"--window" && more) {
            if (swscanf(argv[++i], L"%dx%d", &window_w, &window_h) != 2 || window_w < 1 || window_h < 1) return 2;
        } else if (a == L"--resize" && more) {
            if (swscanf(argv[++i], L"%dx%d@%lf", &resize_w, &resize_h, &resize_at) != 3 || resize_w < 1 || resize_h < 1) return 2;
        } else if (a == L"--teardown") teardown = true;
        else if (a == L"--foreground") foreground = true;
        else if (a == L"--vsync") vsync = true;
        else if (a == L"--hdr") hdr = true;
        else if (a == L"--paper-white" && more) paper_white = _wtof(argv[++i]);
        else if (a == L"--hdr-late" && more) hdr_late = _wtof(argv[++i]);
        else if (a == L"--dump" && more) dump_dir = argv[++i];
        else if (a == L"--dump-frame" && more) dump_frame = _wtol(argv[++i]);
        else {
            std::fprintf(stderr, "unknown option %ls\n", a.c_str());
            return 2;
        }
    }
    if (format_name != L"bgra8" && format_name != L"rgba8" && format_name != L"rgb10" && format_name != L"rgba16f") return 2;
    const DXGI_FORMAT format = format_name == L"bgra8" ? DXGI_FORMAT_B8G8R8A8_UNORM
                               : format_name == L"rgba8" ? DXGI_FORMAT_R8G8B8A8_UNORM
                               : format_name == L"rgba16f" ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R10G10B10A2_UNORM;
    if (format == DXGI_FORMAT_R16G16B16A16_FLOAT) hdr = true;      // a float swap chain is scRGB
    if (hdr && format != DXGI_FORMAT_R16G16B16A16_FLOAT && format != DXGI_FORMAT_R10G10B10A2_UNORM) {
        std::fprintf(stderr, "--hdr needs --format rgb10 (HDR10) or rgba16f (scRGB)\n");
        return 2;
    }
    const bool hdr10 = hdr && format == DXGI_FORMAT_R10G10B10A2_UNORM;
    bool hdr10_declared = false;        // from then on the picture is rendered as HDR10
    if (HMODULE user32 = GetModuleHandleW(L"user32.dll")) {
        typedef BOOL(WINAPI * SetContext)(HANDLE);
        if (auto set_context = reinterpret_cast<SetContext>(reinterpret_cast<void*>(GetProcAddress(user32, "SetProcessDpiAwarenessContext"))))
            set_context(reinterpret_cast<HANDLE>(static_cast<INT_PTR>(-4)));
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<unsigned char> pixels(size_t(image_w) * size_t(image_h) * 4);
    {
        FILE* f = _wfopen(argv[1], L"rb");
        const bool read = f && std::fread(pixels.data(), 1, pixels.size(), f) == pixels.size();
        if (f) std::fclose(f);
        if (!read) {
            std::fprintf(stderr, "cannot read the image\n");
            return 1;
        }
    }

    ComPtr<IDXGIFactory2> factory;
    if (!check(CreateDXGIFactory2(0, IID_PPV_ARGS(factory.GetAddressOf())), "CreateDXGIFactory2")) return 1;
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; adapter_name != L"default"; i++) {
        ComPtr<IDXGIAdapter1> candidate;
        const HRESULT hr = factory->EnumAdapters1(i, &candidate);
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (!check(hr, "EnumAdapters1") || !check(candidate->GetDesc1(&desc), "GetDesc1")) return 1;
        if ((adapter_name == L"nvidia" && desc.VendorId == 0x10DE) || (adapter_name == L"amd" && desc.VendorId == 0x1002)) {
            adapter = candidate;
            std::printf("rendering on \"%ls\" (D3D11)\n", desc.Description);
            break;
        }
    }
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
    if (!check(D3D11CreateDevice(adapter.Get(), adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr,
                                 D3D11_CREATE_DEVICE_BGRA_SUPPORT, &level, 1, D3D11_SDK_VERSION, &device, nullptr, &ctx), "D3D11CreateDevice"))
        return 1;

    const int screen_w = GetSystemMetrics(SM_CXSCREEN), screen_h = GetSystemMetrics(SM_CYSCREEN);
    if (!window_w) {
        window_w = screen_w;
        window_h = screen_h;
    }
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = window_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"VoltaFakeGame11";
    wc.hCursor = LoadCursorW(nullptr, reinterpret_cast<LPCWSTR>(IDC_ARROW));
    if (!RegisterClassExW(&wc)) return 1;
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"Volta fake game (D3D11)", WS_POPUP, 0, 0, window_w, window_h, nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd) return 1;

    constexpr UINT kBuffers = 3;
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = UINT(window_w);
    sd.Height = UINT(window_h);
    sd.Format = format;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kBuffers;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    ComPtr<IDXGISwapChain1> swapchain1;
    if (!check(factory->CreateSwapChainForHwnd(device.Get(), hwnd, &sd, nullptr, nullptr, &swapchain1), "CreateSwapChainForHwnd")) return 1;
    ComPtr<IDXGISwapChain3> swapchain;
    if (!check(swapchain1.As(&swapchain), "IDXGISwapChain3")) return 1;
    swapchain1.Reset();
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    auto declare_hdr10 = [&]() {
        const DXGI_COLOR_SPACE_TYPE space = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        UINT support = 0;
        if (FAILED(swapchain->CheckColorSpaceSupport(space, &support)) || !(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) ||
            FAILED(swapchain->SetColorSpace1(space))) {
            std::fprintf(stderr, "the swap chain does not take the HDR10 colour space\n");
            return false;
        }
        hdr10_declared = true;
        std::printf("colour space: HDR10 (ST.2084, BT.2020), white at %.0f nits\n", paper_white);
        return true;
    };
    if (hdr10 && hdr_late <= 0 && !declare_hdr10()) return 1;
    if (hdr && !hdr10) std::printf("colour space: scRGB, white at %.0f nits\n", paper_white);

    // D3D11 presents buffer 0. DXGI rotates the underlying surfaces on the game's behalf.
    ComPtr<ID3D11Texture2D> backbuffer;
    ComPtr<ID3D11RenderTargetView> target;
    auto get_target = [&]() {
        return check(swapchain->GetBuffer(0, IID_PPV_ARGS(backbuffer.GetAddressOf())), "GetBuffer") &&
               check(device->CreateRenderTargetView(backbuffer.Get(), nullptr, &target), "CreateRenderTargetView");
    };
    if (!get_target()) return 1;

    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(image_w);
    td.Height = UINT(image_h);
    td.MipLevels = td.ArraySize = td.SampleDesc.Count = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init{pixels.data(), UINT(image_w * 4), 0};
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11ShaderResourceView> view;
    if (!check(device->CreateTexture2D(&td, &init, &texture), "CreateTexture2D") ||
        !check(device->CreateShaderResourceView(texture.Get(), nullptr, &view), "CreateShaderResourceView")) return 1;
    texture.Reset();

    auto compile = [](const char* entry, const char* profile, ID3DBlob** blob) {
        ComPtr<ID3DBlob> errors;
        HRESULT hr = D3DCompile(kShader, std::strlen(kShader), "fakegame11", nullptr, nullptr, entry, profile, 0, 0, blob, &errors);
        if (errors) std::fwrite(errors->GetBufferPointer(), 1, errors->GetBufferSize(), stderr);
        return check(hr, entry);
    };
    ComPtr<ID3DBlob> vs_blob, ps_blob;
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    if (!compile("vs_main", "vs_5_0", &vs_blob) || !compile("ps_main", "ps_5_0", &ps_blob) ||
        !check(device->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs), "CreateVertexShader") ||
        !check(device->CreatePixelShader(ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), nullptr, &ps), "CreatePixelShader")) return 1;
    D3D11_SAMPLER_DESC smp{};
    smp.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    smp.AddressU = smp.AddressV = smp.AddressW = D3D11_TEXTURE_ADDRESS_MIRROR;
    smp.MaxLOD = D3D11_FLOAT32_MAX;
    smp.ComparisonFunc = D3D11_COMPARISON_NEVER;
    smp.MaxAnisotropy = 1;
    ComPtr<ID3D11SamplerState> sampler;
    if (!check(device->CreateSamplerState(&smp, &sampler), "CreateSamplerState")) return 1;
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = 8 * sizeof(float);
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    ComPtr<ID3D11Buffer> constants;
    if (!check(device->CreateBuffer(&bd, nullptr, &constants), "CreateBuffer")) return 1;

    ShowWindow(hwnd, foreground ? SW_SHOW : SW_SHOWNOACTIVATE);
    if (foreground) SetForegroundWindow(hwnd);
    const double start = now_s();
    long frames = 0;
    double next = start;
    while (!g_quit && now_s() - start < seconds) {
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if (resize_w > 0 && now_s() - start >= resize_at) {
            ctx->ClearState();
            target.Reset();
            backbuffer.Reset();
            ctx->Flush();
            if (!check(swapchain->ResizeBuffers(kBuffers, UINT(resize_w), UINT(resize_h), format, sd.Flags), "ResizeBuffers") ||
                !get_target() || (hdr10_declared && !declare_hdr10())) return 1;
            window_w = resize_w;
            window_h = resize_h;
            SetWindowPos(hwnd, nullptr, 0, 0, window_w, window_h, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
            std::printf("resized to %dx%d after %ld frames\n", window_w, window_h, frames);
            resize_w = 0;
        }
        if (hdr10 && !hdr10_declared && now_s() - start >= hdr_late && !declare_hdr10()) return 1;
        const double t = now_s() - start;
        const int transfer = hdr10_declared ? VD_TRANSFER_PQ : (hdr && !hdr10 ? VD_TRANSFER_SCRGB : VD_TRANSFER_SDR);
        const float params[8] = {float(t * speed / image_w), float(t * speed * 0.35 / image_h), 0.8f, 0.8f, float(load), float(transfer), float(paper_white), 0};
        ctx->UpdateSubresource(constants.Get(), 0, nullptr, params, 0, 0);
        D3D11_VIEWPORT viewport{0, 0, float(window_w), float(window_h), 0, 1};
        ctx->RSSetViewports(1, &viewport);
        ctx->OMSetRenderTargets(1, target.GetAddressOf(), nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs.Get(), nullptr, 0);
        ctx->PSSetShader(ps.Get(), nullptr, 0);
        ctx->PSSetConstantBuffers(0, 1, constants.GetAddressOf());
        ctx->PSSetSamplers(0, 1, sampler.GetAddressOf());
        ctx->PSSetShaderResources(0, 1, view.GetAddressOf());
        ctx->Draw(3, 0);
        if (!dump_dir.empty() && frames == dump_frame && !dump_source(dump_dir, device.Get(), ctx.Get(), backbuffer.Get(), transfer, paper_white)) {
            std::fprintf(stderr, "cannot dump the game's frame\n");
            return 1;
        }
        if (!check(swapchain->Present(vsync ? 1 : 0, vsync ? 0 : DXGI_PRESENT_ALLOW_TEARING), "Present")) return 1;
        frames++;
        if (fps_cap > 0) {
            next += 1.0 / fps_cap;
            const double wait = next - now_s();
            if (wait > 0.002) Sleep(DWORD((wait - 0.001) * 1000));
            while (now_s() < next) {}
            if (now_s() - next > 0.1) next = now_s();
        }
    }
    const double elapsed = now_s() - start;
    std::printf("fake game: %ld frames in %.1f s = %.1f fps at %dx%d (%ls)\n", frames, elapsed, frames / elapsed, window_w, window_h, format_name.c_str());
    if (!dump_dir.empty() && (dump_frame < 0 || dump_frame >= frames)) {
        std::fprintf(stderr, "requested --dump-frame was not rendered\n");
        return 1;
    }
    // Test both process termination with live objects and an orderly shutdown, just like fakegame12.
    if (!teardown) std::exit(0);
    ctx->ClearState();
    target.Reset();
    backbuffer.Reset();
    view.Reset();
    sampler.Reset();
    constants.Reset();
    vs.Reset();
    ps.Reset();
    ctx->Flush();
    swapchain.Reset();
    ctx.Reset();
    const ULONG left = device.Reset();
    adapter.Reset();
    factory.Reset();
    DestroyWindow(hwnd);
    std::printf("teardown: the device was released with %lu reference(s) left\n", left);
    return 0;
}
