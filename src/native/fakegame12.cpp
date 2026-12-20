// D3D12 stand-in for a game: a borderless window with a flip-model swap chain that pans an image.
//   fakegame12 <image.bgra> <width> <height> [--adapter nvidia|amd|default] [--seconds n] [--fps n] [--speed px/s] [--load taps]
//              [--format bgra8|rgba8|rgb10] [--window WxH] [--vsync] [--hdr] [--resize WxH@seconds] [--teardown]
//              [--inline pack [--size WxH] [--split] [--temporal off] [--dump dir] [--dump-frame n]
//                             [--reuse n] [--bypass] [--osd]]
// Without --inline it is a plain game, the target for the injected hook and for the ReShade add-on. With --inline
// it calls the bridge itself, which tests the shared-buffer path without any injection. Esc or a mouse click closes it.
//   --hdr        declares the swap chain HDR10 (ST.2084, BT.2020), as a game with HDR switched on does
//   --resize     resizes the swap chain and the window at that time, waiting only for its own rendering before
//   --teardown   releases every D3D object before it exits, the device last (the default is to just leave)
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "d3d12_bridge.h"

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
    float3 burn = 0;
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

static void log_line(const char* message)
{
    std::printf("bridge: %s\n", message);
    std::fflush(stdout);
}

static bool check(HRESULT hr, const char* what)
{
    if (SUCCEEDED(hr)) return true;
    std::fprintf(stderr, "%s failed: 0x%08lx\n", what, static_cast<unsigned long>(hr));
    return false;
}

static void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = resource;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    list->ResourceBarrier(1, &b);
}

int wmain(int argc, wchar_t** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: fakegame12 <image.bgra> <width> <height> [--adapter nvidia|amd|default] [--seconds n] [--fps n] [--speed px/s]\n"
                             "                  [--load taps] [--format bgra8|rgba8|rgb10] [--window WxH] [--vsync]\n"
                             "                  [--hdr] [--resize WxH@seconds] [--teardown]\n"
                             "                  [--inline pack [--size WxH] [--split] [--temporal off] [--dump dir] [--dump-frame n]]\n");
        return 2;
    }
    const int image_w = _wtoi(argv[2]), image_h = _wtoi(argv[3]);
    std::wstring adapter_name = L"nvidia", format_name = L"rgb10", inline_pack, dump_dir;
    double seconds = 10, fps_cap = 0, speed = 120, load = 0;
    int window_w = 0, window_h = 0, plan_w = 0, plan_h = 0;
    long dump_frame = 60;
    int reuse = 0;
    bool vsync = false, bypass = false, osd = false, hdr = false, teardown = false;
    int resize_w = 0, resize_h = 0;
    double resize_at = 0;
    BridgeFrameOptions frame_options;
    for (int i = 4; i < argc; i++) {
        const std::wstring a = argv[i];
        const bool more = i + 1 < argc;
        if (a == L"--adapter" && more) adapter_name = argv[++i];
        else if (a == L"--seconds" && more) seconds = _wtof(argv[++i]);
        else if (a == L"--fps" && more) fps_cap = _wtof(argv[++i]);
        else if (a == L"--speed" && more) speed = _wtof(argv[++i]);
        else if (a == L"--load" && more) load = _wtof(argv[++i]);
        else if (a == L"--format" && more) format_name = argv[++i];
        else if (a == L"--window" && more) swscanf(argv[++i], L"%dx%d", &window_w, &window_h);
        else if (a == L"--vsync") vsync = true;
        else if (a == L"--hdr") hdr = true;
        else if (a == L"--resize" && more) swscanf(argv[++i], L"%dx%d@%lf", &resize_w, &resize_h, &resize_at);
        else if (a == L"--teardown") teardown = true;
        else if (a == L"--inline" && more) inline_pack = argv[++i];
        else if (a == L"--size" && more) swscanf(argv[++i], L"%dx%d", &plan_w, &plan_h);
        else if (a == L"--split") frame_options.split = true;
        else if (a == L"--temporal" && more) frame_options.temporal = std::wstring(argv[++i]) == L"off" ? VD_TEMPORAL_OFF : VD_TEMPORAL_ZERO;
        else if (a == L"--dump" && more) dump_dir = argv[++i];
        else if (a == L"--dump-frame" && more) dump_frame = _wtol(argv[++i]);
        else if (a == L"--reuse" && more) reuse = _wtoi(argv[++i]);
        else if (a == L"--bypass") bypass = true;
        else if (a == L"--osd") osd = true;
        else {
            std::fprintf(stderr, "unknown option %ls\n", a.c_str());
            return 2;
        }
    }
    const DXGI_FORMAT format = format_name == L"bgra8" ? DXGI_FORMAT_B8G8R8A8_UNORM
                               : format_name == L"rgba8" ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R10G10B10A2_UNORM;
    if (HMODULE user32 = GetModuleHandleW(L"user32.dll")) {
        typedef BOOL(WINAPI * SetContext)(HANDLE);
        if (auto set_context = reinterpret_cast<SetContext>(reinterpret_cast<void*>(GetProcAddress(user32, "SetProcessDpiAwarenessContext"))))
            set_context(reinterpret_cast<HANDLE>(static_cast<INT_PTR>(-4)));
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<unsigned char> pixels(size_t(image_w) * size_t(image_h) * 4);
    {
        FILE* f = _wfopen(argv[1], L"rb");
        if (!f || std::fread(pixels.data(), 1, pixels.size(), f) != pixels.size()) {
            std::fprintf(stderr, "cannot read the image\n");
            return 1;
        }
        std::fclose(f);
    }

    IDXGIFactory4* factory = nullptr;
    if (!check(CreateDXGIFactory2(0, __uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)), "CreateDXGIFactory2")) return 1;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT a = 0;; a++) {
        IDXGIAdapter1* candidate = nullptr;
        if (factory->EnumAdapters1(a, &candidate) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc;
        candidate->GetDesc1(&desc);
        const bool match = (adapter_name == L"nvidia" && desc.VendorId == 0x10DE) || (adapter_name == L"amd" && desc.VendorId == 0x1002);
        if (match && !adapter) {
            adapter = candidate;
            std::printf("rendering on \"%ls\" (D3D12)\n", desc.Description);
        } else {
            candidate->Release();
        }
    }
    ID3D12Device* device = nullptr;
    if (!check(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&device)), "D3D12CreateDevice")) return 1;
    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* queue = nullptr;
    if (!check(device->CreateCommandQueue(&queue_desc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue)), "CreateCommandQueue")) return 1;

    const int screen_w = GetSystemMetrics(SM_CXSCREEN), screen_h = GetSystemMetrics(SM_CYSCREEN);
    if (!window_w) {
        window_w = screen_w;
        window_h = screen_h;
    }
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = window_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"VoltaFakeGame12";
    wc.hCursor = LoadCursorW(nullptr, reinterpret_cast<LPCWSTR>(IDC_ARROW));
    RegisterClassExW(&wc);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"Volta fake game (D3D12)", WS_POPUP, 0, 0, window_w, window_h, nullptr, nullptr, wc.hInstance, nullptr);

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
    IDXGISwapChain1* swapchain1 = nullptr;
    if (!check(factory->CreateSwapChainForHwnd(queue, hwnd, &sd, nullptr, nullptr, &swapchain1), "CreateSwapChainForHwnd")) return 1;
    IDXGISwapChain3* swapchain = nullptr;
    if (!check(swapchain1->QueryInterface(__uuidof(IDXGISwapChain3), reinterpret_cast<void**>(&swapchain)), "IDXGISwapChain3")) return 1;
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    if (hdr) {
        const DXGI_COLOR_SPACE_TYPE hdr10 = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        UINT support = 0;
        if (FAILED(swapchain->CheckColorSpaceSupport(hdr10, &support)) || !(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) ||
            FAILED(swapchain->SetColorSpace1(hdr10))) {
            std::fprintf(stderr, "the swap chain does not take the HDR10 colour space\n");
            return 1;
        }
        std::printf("colour space: HDR10 (ST.2084, BT.2020)\n");
    }

    D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
    heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    heap_desc.NumDescriptors = kBuffers;
    ID3D12DescriptorHeap* rtv_heap = nullptr;
    if (!check(device->CreateDescriptorHeap(&heap_desc, __uuidof(ID3D12DescriptorHeap), reinterpret_cast<void**>(&rtv_heap)), "RTV heap")) return 1;
    heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_desc.NumDescriptors = 1;
    heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ID3D12DescriptorHeap* srv_heap = nullptr;
    if (!check(device->CreateDescriptorHeap(&heap_desc, __uuidof(ID3D12DescriptorHeap), reinterpret_cast<void**>(&srv_heap)), "SRV heap")) return 1;
    const UINT rtv_step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    ID3D12Resource* backbuffers[kBuffers] = {};
    D3D12_CPU_DESCRIPTOR_HANDLE rtvs[kBuffers] = {};
    for (UINT i = 0; i < kBuffers; i++) {
        if (!check(swapchain->GetBuffer(i, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&backbuffers[i])), "GetBuffer")) return 1;
        rtvs[i] = rtv_heap->GetCPUDescriptorHandleForHeapStart();
        rtvs[i].ptr += SIZE_T(i) * rtv_step;
        device->CreateRenderTargetView(backbuffers[i], nullptr, rtvs[i]);
    }

    // root signature: the image, eight float constants, one sampler
    D3D12_DESCRIPTOR_RANGE range{};
    range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range.NumDescriptors = 1;
    D3D12_ROOT_PARAMETER root_params[2] = {};
    root_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    root_params[0].DescriptorTable.NumDescriptorRanges = 1;
    root_params[0].DescriptorTable.pDescriptorRanges = &range;
    root_params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    root_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    root_params[1].Constants.Num32BitValues = 8;
    root_params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_STATIC_SAMPLER_DESC sampler{};
    sampler.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;
    sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_ROOT_SIGNATURE_DESC root_desc{};
    root_desc.NumParameters = 2;
    root_desc.pParameters = root_params;
    root_desc.NumStaticSamplers = 1;
    root_desc.pStaticSamplers = &sampler;
    ID3DBlob *root_blob = nullptr, *errors = nullptr, *vs_blob = nullptr, *ps_blob = nullptr;
    if (!check(D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &root_blob, &errors), "D3D12SerializeRootSignature")) return 1;
    ID3D12RootSignature* root = nullptr;
    if (!check(device->CreateRootSignature(0, root_blob->GetBufferPointer(), root_blob->GetBufferSize(), __uuidof(ID3D12RootSignature),
                                           reinterpret_cast<void**>(&root)),
               "CreateRootSignature"))
        return 1;
    D3DCompile(kShader, std::strlen(kShader), "fakegame12", nullptr, nullptr, "vs_main", "vs_5_0", 0, 0, &vs_blob, &errors);
    D3DCompile(kShader, std::strlen(kShader), "fakegame12", nullptr, nullptr, "ps_main", "ps_5_0", 0, 0, &ps_blob, &errors);
    if (!vs_blob || !ps_blob) {
        std::fprintf(stderr, "shader compilation failed\n");
        return 1;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc{};
    pso_desc.pRootSignature = root;
    pso_desc.VS = {vs_blob->GetBufferPointer(), vs_blob->GetBufferSize()};
    pso_desc.PS = {ps_blob->GetBufferPointer(), ps_blob->GetBufferSize()};
    pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso_desc.SampleMask = 0xFFFFFFFFu;
    pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats[0] = format;
    pso_desc.SampleDesc.Count = 1;
    ID3D12PipelineState* pso = nullptr;
    if (!check(device->CreateGraphicsPipelineState(&pso_desc, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(&pso)), "CreateGraphicsPipelineState"))
        return 1;

    ID3D12CommandAllocator* allocators[kBuffers] = {};
    for (auto& allocator : allocators)
        if (!check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator), reinterpret_cast<void**>(&allocator)),
                   "CreateCommandAllocator"))
            return 1;
    ID3D12GraphicsCommandList* list = nullptr;
    if (!check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0], nullptr, __uuidof(ID3D12GraphicsCommandList),
                                         reinterpret_cast<void**>(&list)),
               "CreateCommandList"))
        return 1;
    ID3D12Fence* fence = nullptr;
    if (!check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence)), "CreateFence")) return 1;
    const HANDLE fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fence_value = 0, buffer_done[kBuffers] = {};
    auto wait_fence = [&](UINT64 value) {
        if (fence->GetCompletedValue() >= value) return;
        fence->SetEventOnCompletion(value, fence_event);
        WaitForSingleObject(fence_event, 5000);
    };

    // the image
    D3D12_RESOURCE_DESC texture_desc{};
    texture_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texture_desc.Width = UINT64(image_w);
    texture_desc.Height = UINT(image_h);
    texture_desc.DepthOrArraySize = 1;
    texture_desc.MipLevels = 1;
    texture_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    texture_desc.SampleDesc.Count = 1;
    D3D12_HEAP_PROPERTIES default_heap{}, upload_heap{};
    default_heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    upload_heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    ID3D12Resource *texture = nullptr, *upload = nullptr;
    if (!check(device->CreateCommittedResource(&default_heap, D3D12_HEAP_FLAG_NONE, &texture_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               __uuidof(ID3D12Resource), reinterpret_cast<void**>(&texture)),
               "texture"))
        return 1;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 upload_bytes = 0;
    device->GetCopyableFootprints(&texture_desc, 0, 1, 0, &footprint, nullptr, nullptr, &upload_bytes);
    D3D12_RESOURCE_DESC upload_desc{};
    upload_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    upload_desc.Width = upload_bytes;
    upload_desc.Height = 1;
    upload_desc.DepthOrArraySize = 1;
    upload_desc.MipLevels = 1;
    upload_desc.SampleDesc.Count = 1;
    upload_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (!check(device->CreateCommittedResource(&upload_heap, D3D12_HEAP_FLAG_NONE, &upload_desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                               __uuidof(ID3D12Resource), reinterpret_cast<void**>(&upload)),
               "upload buffer"))
        return 1;
    {
        void* mapped = nullptr;
        if (!check(upload->Map(0, nullptr, &mapped), "Map")) return 1;
        for (int y = 0; y < image_h; y++)
            std::memcpy(static_cast<unsigned char*>(mapped) + size_t(y) * footprint.Footprint.RowPitch, pixels.data() + size_t(y) * image_w * 4,
                        size_t(image_w) * 4);
        upload->Unmap(0, nullptr);
        D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
        dst.pResource = texture;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.pResource = upload;
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = footprint;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        barrier(list, texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        list->Close();
        ID3D12CommandList* lists[1] = {list};
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence, ++fence_value);
        wait_fence(fence_value);
    }
    device->CreateShaderResourceView(texture, nullptr, srv_heap->GetCPUDescriptorHandleForHeapStart());

    VdEngine* engine = nullptr;
    D3D12Bridge bridge;
    if (!inline_pack.empty()) {
        if (vd_create(inline_pack.c_str(), -1, VD_SCHED_BLOCKING, &engine)) {
            std::fprintf(stderr, "runtime: %s\n", vd_last_error());
            return 1;
        }
        if (!bridge.init(engine, device, queue, log_line)) return 1;
        if (plan_w) {
            int choice = -1;
            for (size_t i = 0; i < bridge.plans().size(); i++)
                if (bridge.plans()[i].first == plan_w && bridge.plans()[i].second == plan_h) choice = int(i);
            if (choice < 0) {
                std::fprintf(stderr, "the pack has no plan for %dx%d\n", plan_w, plan_h);
                return 1;
            }
            bridge.set_plan_choice(choice);
        }
    }

    ShowWindow(hwnd, SW_SHOW);
    {
        const DWORD other = GetWindowThreadProcessId(GetForegroundWindow(), nullptr);
        const DWORD self = GetCurrentThreadId();
        if (other && other != self) AttachThreadInput(self, other, TRUE);
        BringWindowToTop(hwnd);
        SetForegroundWindow(hwnd);
        if (other && other != self) AttachThreadInput(self, other, FALSE);
        std::printf("foreground: %s\n", GetForegroundWindow() == hwnd ? "yes" : "no");
    }

    const double start = now_s();
    long frames = 0, processed = 0, osd_frames = 0;
    double next = start, osd_time = -1.0;
    UINT64 rendered_value = 0;      // --resize: the game's own rendering of the last frame
    while (!g_quit && now_s() - start < seconds) {
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if (resize_w > 0 && now_s() - start >= resize_at) {
            // Like a game changing its resolution: it waits for what it rendered itself, not for what others
            // put on its queue afterwards, lets go of the buffers and asks for new ones.
            wait_fence(rendered_value);
            for (auto& backbuffer : backbuffers) {
                backbuffer->Release();
                backbuffer = nullptr;
            }
            if (!check(swapchain->ResizeBuffers(kBuffers, UINT(resize_w), UINT(resize_h), format, sd.Flags), "ResizeBuffers")) return 1;
            for (UINT i = 0; i < kBuffers; i++) {
                if (!check(swapchain->GetBuffer(i, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&backbuffers[i])), "GetBuffer")) return 1;
                device->CreateRenderTargetView(backbuffers[i], nullptr, rtvs[i]);
                buffer_done[i] = 0;
            }
            window_w = resize_w;
            window_h = resize_h;
            SetWindowPos(hwnd, nullptr, 0, 0, window_w, window_h, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
            std::printf("resized to %dx%d after %ld frames\n", window_w, window_h, frames);
            resize_w = 0;
        }
        const UINT index = swapchain->GetCurrentBackBufferIndex();
        wait_fence(buffer_done[index]);
        allocators[index]->Reset();
        list->Reset(allocators[index], pso);
        const double t = now_s() - start;
        const float params[8] = {float(t * speed / image_w), float(t * speed * 0.35 / image_h), 0.8f, 0.8f, float(load), 0, 0, 0};
        barrier(list, backbuffers[index], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        const D3D12_VIEWPORT viewport{0, 0, float(window_w), float(window_h), 0, 1};
        const D3D12_RECT scissor{0, 0, window_w, window_h};
        list->RSSetViewports(1, &viewport);
        list->RSSetScissorRects(1, &scissor);
        list->OMSetRenderTargets(1, &rtvs[index], FALSE, nullptr);
        list->SetGraphicsRootSignature(root);
        list->SetDescriptorHeaps(1, &srv_heap);
        list->SetGraphicsRootDescriptorTable(0, srv_heap->GetGPUDescriptorHandleForHeapStart());
        list->SetGraphicsRoot32BitConstants(1, 8, params, 0);
        list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list->DrawInstanced(3, 1, 0, 0);
        barrier(list, backbuffers[index], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        list->Close();
        ID3D12CommandList* lists[1] = {list};
        queue->ExecuteCommandLists(1, lists);
        if (resize_w > 0) {
            queue->Signal(fence, ++fence_value);
            rendered_value = fence_value;
        }

        if (engine) {
            BridgeFrameOptions options = frame_options;
            options.mode = bypass ? VD_SHARED_BYPASS : (reuse > 0 && frames % (reuse + 1) != 0 ? VD_SHARED_REUSE : VD_SHARED_FULL);
            if (osd && t - osd_time >= 0.5) {
                wchar_t text[160];
                swprintf(text, 160, L"DLSS 5 test  |  %dx%d  |  network %.1f ms  |  %.0f fps", bridge.work_width(), bridge.work_height(), bridge.gpu_ms(),
                         double(frames - osd_frames) / (t - osd_time));
                bridge.set_osd(text);
                osd_time = t;
                osd_frames = frames;
            }
            if (bridge.process(backbuffers[index], options)) processed++;
            if (!dump_dir.empty() && frames == dump_frame) bridge.dump(dump_dir);
        }
        const HRESULT hr = swapchain->Present(vsync ? 1 : 0, vsync ? 0 : DXGI_PRESENT_ALLOW_TEARING);
        if (FAILED(hr)) {
            std::fprintf(stderr, "Present failed: 0x%08lx\n", static_cast<unsigned long>(hr));
            break;
        }
        queue->Signal(fence, ++fence_value);
        buffer_done[index] = fence_value;
        frames++;
        if (fps_cap > 0) {
            next += 1.0 / fps_cap;
            const double wait = next - now_s();
            if (wait > 0.002) Sleep(DWORD((wait - 0.001) * 1000));
            while (now_s() < next) {}
            if (now_s() - next > 0.1) next = now_s();
        }
    }
    wait_fence(fence_value);
    const double elapsed = now_s() - start;
    std::printf("fake game: %ld frames in %.1f s = %.1f fps at %dx%d (%ls)", frames, elapsed, frames / elapsed, window_w, window_h, format_name.c_str());
    if (engine) std::printf(", %ld frames processed inline at %dx%d", processed, bridge.work_width(), bridge.work_height());
    std::printf("\n");
    bridge.shutdown();
    if (engine) vd_destroy(engine);
    if (teardown) {
        // What a game that shuts down in order does. Whoever sits between the game and D3D (ReShade and its
        // add-ons, for one) gets to see the swap chain and the device go away.
        for (auto& backbuffer : backbuffers) backbuffer->Release();
        swapchain->Release();
        swapchain1->Release();
        texture->Release();
        upload->Release();
        pso->Release();
        root->Release();
        list->Release();
        for (auto& allocator : allocators) allocator->Release();
        fence->Release();
        rtv_heap->Release();
        srv_heap->Release();
        queue->Release();
        const ULONG left = device->Release();
        if (adapter) adapter->Release();
        factory->Release();
        DestroyWindow(hwnd);
        std::printf("teardown: the device was released with %lu reference(s) left\n", left);
    }
    return 0;
}
