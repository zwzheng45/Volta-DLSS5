// Stand-in for a borderless game: a full-monitor window that pans an image, rendered with D3D11 on a chosen adapter.
//   fakegame <image.bgra> <width> <height> [--adapter nvidia|amd|default] [--seconds n] [--fps n] [--speed px_per_s] [--window WxH]
// Esc or a mouse click closes it.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char* kShader = R"(
Texture2D image : register(t0);
SamplerState wrap_linear : register(s0);
cbuffer Params : register(b0) { float2 offset; float2 scale; float load; float3 pad; };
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
    float3 burn = 0;                      // --load: extra texture fetches that stand in for a game's GPU load
    int n = (int)load;
    for (int k = 0; k < n; k++) burn += image.SampleLevel(wrap_linear, uv + float2(k * 0.00037, k * 0.00011), 0).rgb;
    return float4(c + burn * 1e-9, 1);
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

int wmain(int argc, wchar_t** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: fakegame <image.bgra> <width> <height> [--adapter nvidia|amd|default] [--seconds n] [--fps n] [--speed px/s]\n"
                             "                [--load taps] [--window WxH]\n");
        return 2;
    }
    const int image_w = _wtoi(argv[2]), image_h = _wtoi(argv[3]);
    std::wstring adapter_name = L"nvidia";
    double seconds = 10, fps_cap = 0, speed = 120, load = 0;
    int window_w = 0, window_h = 0;
    for (int i = 4; i < argc; i++) {
        const std::wstring a = argv[i];
        if (a == L"--adapter" && i + 1 < argc) adapter_name = argv[++i];
        else if (a == L"--seconds" && i + 1 < argc) seconds = _wtof(argv[++i]);
        else if (a == L"--fps" && i + 1 < argc) fps_cap = _wtof(argv[++i]);
        else if (a == L"--speed" && i + 1 < argc) speed = _wtof(argv[++i]);
        else if (a == L"--load" && i + 1 < argc) load = _wtof(argv[++i]);
        else if (a == L"--window" && i + 1 < argc) swscanf(argv[++i], L"%dx%d", &window_w, &window_h);
    }
    if (HMODULE user32 = GetModuleHandleW(L"user32.dll")) {
        typedef BOOL(WINAPI * SetContext)(HANDLE);
        if (auto set_context = reinterpret_cast<SetContext>(reinterpret_cast<void*>(GetProcAddress(user32, "SetProcessDpiAwarenessContext"))))
            set_context(reinterpret_cast<HANDLE>(static_cast<INT_PTR>(-4)));
    }
    std::vector<unsigned char> pixels(size_t(image_w) * size_t(image_h) * 4);
    {
        FILE* f = _wfopen(argv[1], L"rb");
        if (!f || std::fread(pixels.data(), 1, pixels.size(), f) != pixels.size()) {
            std::fprintf(stderr, "cannot read the image\n");
            return 1;
        }
        std::fclose(f);
    }

    IDXGIFactory1* factory = nullptr;
    CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
    IDXGIAdapter1* adapter = nullptr;
    for (UINT a = 0;; a++) {
        IDXGIAdapter1* candidate = nullptr;
        if (factory->EnumAdapters1(a, &candidate) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc;
        candidate->GetDesc1(&desc);
        const bool match = (adapter_name == L"nvidia" && desc.VendorId == 0x10DE) || (adapter_name == L"amd" && desc.VendorId == 0x1002);
        if (match && !adapter) {
            adapter = candidate;
            std::printf("rendering on \"%ls\"\n", desc.Description);
        } else {
            candidate->Release();
        }
    }
    if (!adapter && adapter_name != L"default") std::printf("adapter \"%ls\" not found, using the default\n", adapter_name.c_str());

    const int screen_w = GetSystemMetrics(SM_CXSCREEN), screen_h = GetSystemMetrics(SM_CYSCREEN);
    if (!window_w) { window_w = screen_w; window_h = screen_h; }
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = window_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"VoltaFakeGame";
    wc.hCursor = LoadCursorW(nullptr, reinterpret_cast<LPCWSTR>(IDC_ARROW));
    RegisterClassExW(&wc);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"Volta fake game", WS_POPUP, 0, 0, window_w, window_h, nullptr, nullptr, wc.hInstance, nullptr);

    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    D3D_FEATURE_LEVEL level;
    HRESULT hr = D3D11CreateDevice(adapter, adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                                   nullptr, 0, D3D11_SDK_VERSION, &device, &level, &ctx);
    if (FAILED(hr)) {
        std::fprintf(stderr, "D3D11CreateDevice failed: 0x%08lx\n", static_cast<unsigned long>(hr));
        return 1;
    }
    IDXGIFactory2* factory2 = nullptr;
    factory->QueryInterface(__uuidof(IDXGIFactory2), reinterpret_cast<void**>(&factory2));
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = UINT(window_w);
    sd.Height = UINT(window_h);
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    IDXGISwapChain1* swapchain = nullptr;
    hr = factory2->CreateSwapChainForHwnd(device, hwnd, &sd, nullptr, nullptr, &swapchain);
    if (FAILED(hr)) {
        std::fprintf(stderr, "CreateSwapChainForHwnd failed: 0x%08lx\n", static_cast<unsigned long>(hr));
        return 1;
    }

    D3D11_TEXTURE2D_DESC td{};
    td.Width = UINT(image_w); td.Height = UINT(image_h); td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init{pixels.data(), UINT(image_w * 4), 0};
    ID3D11Texture2D* texture = nullptr;
    device->CreateTexture2D(&td, &init, &texture);
    ID3D11ShaderResourceView* view = nullptr;
    device->CreateShaderResourceView(texture, nullptr, &view);

    ID3DBlob *vs_blob = nullptr, *ps_blob = nullptr, *errors = nullptr;
    D3DCompile(kShader, std::strlen(kShader), "fakegame", nullptr, nullptr, "vs_main", "vs_5_0", 0, 0, &vs_blob, &errors);
    D3DCompile(kShader, std::strlen(kShader), "fakegame", nullptr, nullptr, "ps_main", "ps_5_0", 0, 0, &ps_blob, &errors);
    if (!vs_blob || !ps_blob) {
        std::fprintf(stderr, "shader compilation failed\n");
        return 1;
    }
    ID3D11VertexShader* vs = nullptr;
    ID3D11PixelShader* ps = nullptr;
    device->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs);
    device->CreatePixelShader(ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), nullptr, &ps);
    D3D11_SAMPLER_DESC smp{};
    smp.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    smp.AddressU = smp.AddressV = smp.AddressW = D3D11_TEXTURE_ADDRESS_MIRROR;
    smp.MaxLOD = D3D11_FLOAT32_MAX;
    ID3D11SamplerState* sampler = nullptr;
    device->CreateSamplerState(&smp, &sampler);
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = 32; bd.Usage = D3D11_USAGE_DYNAMIC; bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Buffer* constants = nullptr;
    device->CreateBuffer(&bd, nullptr, &constants);

    ShowWindow(hwnd, SW_SHOW);
    {
        // A process started in the background may not take the foreground on its own: borrow the input state of
        // the thread that owns the current foreground window.
        const DWORD other = GetWindowThreadProcessId(GetForegroundWindow(), nullptr);
        const DWORD self = GetCurrentThreadId();
        if (other && other != self) AttachThreadInput(self, other, TRUE);
        BringWindowToTop(hwnd);
        SetForegroundWindow(hwnd);
        if (other && other != self) AttachThreadInput(self, other, FALSE);
        std::printf("foreground: %s\n", GetForegroundWindow() == hwnd ? "yes" : "no");
        std::fflush(stdout);
    }
    const double start = now_s();
    long frames = 0;
    double next = start;
    while (!g_quit && now_s() - start < seconds) {
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        const double t = now_s() - start;
        float params[8] = {float(t * speed / image_w), float(t * speed * 0.35 / image_h), 0.8f, 0.8f, float(load), 0, 0, 0};
        D3D11_MAPPED_SUBRESOURCE mapped;
        ctx->Map(constants, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped);
        std::memcpy(mapped.pData, params, sizeof(params));
        ctx->Unmap(constants, 0);
        ID3D11Texture2D* backbuffer = nullptr;
        swapchain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&backbuffer));
        ID3D11RenderTargetView* target = nullptr;
        device->CreateRenderTargetView(backbuffer, nullptr, &target);
        D3D11_VIEWPORT viewport{0, 0, float(window_w), float(window_h), 0, 1};
        ctx->RSSetViewports(1, &viewport);
        ctx->OMSetRenderTargets(1, &target, nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs, nullptr, 0);
        ctx->PSSetShader(ps, nullptr, 0);
        ctx->PSSetConstantBuffers(0, 1, &constants);
        ctx->PSSetSamplers(0, 1, &sampler);
        ctx->PSSetShaderResources(0, 1, &view);
        ctx->Draw(3, 0);
        target->Release();
        backbuffer->Release();
        swapchain->Present(fps_cap > 0 ? 0 : 1, fps_cap > 0 ? DXGI_PRESENT_ALLOW_TEARING : 0);
        frames++;
        if (fps_cap > 0) {
            next += 1.0 / fps_cap;
            const double wait = next - now_s();
            if (wait > 0.002) Sleep(DWORD((wait - 0.001) * 1000));
            while (now_s() < next) {}
        }
    }
    const double elapsed = now_s() - start;
    std::printf("fake game: %ld frames in %.1f s = %.1f fps at %dx%d\n", frames, elapsed, frames / elapsed, window_w, window_h);
    return 0;
}
