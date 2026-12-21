# Volta-DLSS5

[简体中文](README.md) | **English**

Volta-DLSS5 runs **DLSS 5 Neural Rendering (NR)** on **NVIDIA Volta GPUs** (`sm_70`, Tesla V100 and Titan V). It combines a standalone CUDA inference engine for the 31-block Small model from `nvngx_dlssnr.dll` 310.9.16 with D3D11 and D3D12 game integration on Windows.

[Download the one-click package from Releases](https://github.com/zwzheng45/Volta-DLSS5/releases) · [Quick start](#quick-start) · [Build from source](#building-packaging-and-testing)

- **Volta Tensor Cores.** Handwritten WMMA kernels (`m16n16k16` and `m32n8k16`), fused window attention, vectorized FP16x2 operations and CUDA Graph capture bring full-network inference to **3.7–15.9 ms** on a Tesla V100 at `640×360` through `1920×1080`. Output reaches **48.4 dB PSNR** and `0.9966` correlation against NVIDIA's reference.
- **Zero-copy processing and HDR.** D3D12 shared heaps and fences (`ID3D12Fence`) keep downsampling, inference, compositing and the on-screen display (OSD) in GPU memory. D3D11 shares textures with a D3D12 device on the same GPU. The pipeline supports SDR, HDR10 (PQ / BT.2020) and scRGB, preserving highlights and wide-gamut colors.
- **ReShade add-on and installer.** [`volta-dlss5.addon64`](native/addon.cpp) provides a bilingual English and Chinese panel for D3D11 and D3D12. Place NR before or after effects, or between them with [`VoltaDLSS5.fx`](native/VoltaDLSS5.fx). Adjust NR Skin, run one to four passes with individual settings, and control Edit Strength and Multi-Pass Delta. [`Volta-Setup.exe`](docs/ReShade.en.md#installing-with-volta-setup) detects compatible components, backs up original files, checks and repairs installations, and handles removal.
- **D3D12 upscaling and reprojection.** Use automatic or manual setup for OptiScaler (DLSS input with XeSS, FSR or native 1:1 passthrough) and the game's own FSR or XeSS implementation. NR can run before or after upscaling, using scene motion vectors and depth to handle motion and occlusion.
- **Two options that leave the game directory untouched.** [`dlss5.exe`](native/loader.cpp) loads [`voltanr_hook.dll`](native/hook.cpp) in `HOOK` or `DIRECT` mode, or loads an external `ReShade64.asi` in `DIRECT` mode. The standalone [`voltanr.exe`](native/voltanr.cpp) overlay uses DXGI Desktop Duplication and runs entirely outside the game process.
- **Driver-only inference and local model conversion.** The runtime loads `nvcuda.dll` dynamically. You can run it without Python or the CUDA Toolkit. The CPU-only [`model_tool.exe`](docs/ModelTool.en.md) builds and verifies `vdlss_small.pack` from your own weights.

### Guides

| Guide | What it covers |
| :--- | :--- |
| [ReShade add-on and installation](docs/ReShade.en.md) | Install, check, repair or uninstall the add-on. Configure external injection, appearance, multiple passes, processing order and all `ReShade.ini` settings. |
| [D3D12 upscaling adapters](docs/UpscaleAdapters.en.md) | Detect native FSR and XeSS, route DLSS through OptiScaler, switch outputs in the panel and install adapters manually. Includes interface requirements. |
| [Building a Small model pack locally](docs/ModelTool.en.md) | Use `model_tool.exe` and the weight-free `vdlss_small.vdt` template to build and verify a pack on your CPU. |

---

## Contents

- [Architecture](#architecture)
- [Implementation](#implementation)
- [Performance and accuracy](#performance-and-accuracy)
- [Quick start](#quick-start)
- [Command-line options and hotkeys](#command-line-options-and-hotkeys)
- [Building, packaging and testing](#building-packaging-and-testing)
- [Repository layout](#repository-layout)
- [Limitations and troubleshooting](#limitations-and-troubleshooting)
- [Disclaimer and license](#disclaimer-and-license)

---

## Architecture

### Why Volta needs a separate engine

1. **GPU instructions.** The kernels in `nvngx_dlssnr.dll` for Ampere and newer GPUs use `mma.sync.aligned.m16n8k16` and `cp.async`. Volta (`sm_70`) Tensor Cores expose `wmma` and lack native FP8 hardware. Running the network on Volta requires different operators, weight layouts and execution graphs.
2. **Game integration.** Most games do not call NGX Feature 18 (Neural Rendering) directly. The ReShade add-on, D3D12 upscaling adapters, in-process swap chain hook and external overlay provide ways to insert NR into the rendering pipeline.

### Pipeline overview

```mermaid
flowchart LR
    subgraph Offline["Offline build (CUDA 12.4 ptxas or CPU template conversion)"]
        W["Small logical weights<br/>safetensors"] --> P["Volta fragment layout<br/>+ in-graph GEMM tuning"]
        K["sm_70 CUDA kernels<br/>kernels/*.cu"] --> P
        P --> PACK["Single model pack<br/>vdlss_small.pack (~252 MiB)"]
    end

    subgraph Entry["Choose one integration"]
        R["ReShade add-on (recommended)<br/>volta-dlss5.addon64<br/>D3D11 / D3D12 + upscaling adapters"]
        H["Lightweight loader<br/>dlss5.exe + voltanr_hook.dll<br/>Game directory unchanged (D3D12)"]
        O["Desktop overlay<br/>voltanr.exe<br/>No injection (borderless window)"]
    end

    subgraph Runtime["Volta runtime (zero-copy GPU processing)"]
        B["D3D12Bridge / D3D11Bridge<br/>Shared heaps and fences<br/>HDR and scene reprojection"]
        E["vdlss C++ runtime<br/>CUDA Driver API + CUDA Graph (sm_70)"]
        PACK --> E
        B <-->|"Zero-copy access and async fences"| E
        B --> OUT["Write back in place and present"]
    end

    R --> B
    H --> B
    O --> E
```

### Choosing an integration

| Feature | ReShade add-on (recommended) | `dlss5.exe` + `voltanr_hook.dll` | `voltanr.exe` desktop overlay |
| :--- | :--- | :--- | :--- |
| Graphics API | D3D11 / D3D12 | D3D12 | Any API with borderless desktop capture |
| Color support | SDR / HDR10 / scRGB | SDR / HDR10 / scRGB | SDR only |
| Changes to the game directory | Standard setup writes files. External loading with `dlss5.exe --reshade` leaves it unchanged. | None | None |
| In-game controls | Full ReShade panel in English and Chinese, plus effect ordering | Hotkeys and compact OSD | Hotkeys and compact OSD |
| Appearance and passes | Style, local tone, structure, NR Skin, 1–4 passes, Edit Strength, Multi-Pass Delta and NR strength | Style, local tone, structure, strength and reuse interval | Style, local tone, structure, strength and Smooth / Exact modes |
| D3D12 upscaling, motion and depth | DLSS via OptiScaler, native FSR or native XeSS. NR can run before or after upscaling. | No adapters. History assumes zero motion. | No adapters. History assumes zero motion. |
| Best fit | Everyday single-player use, combining effects and integrating with upscalers | Lightweight D3D12 use, benchmarking or external loading | Borderless games where you want to keep DLLs out of the process |

---

## Implementation

### 1. Volta `sm_70` Tensor Core kernels (`kernels/`)

#### WMMA matrix multiplication

- [`gemm16.cu`](kernels/gemm16.cu) uses `wmma m16n16k16` for tiled GEMM. Each thread block stages tiles in shared memory, prefetches into registers and writes back through a bank-conflict-free `16×24` `union` buffer. The kernel fuses per-channel residuals (`R * Dvec`), gated activation and 4-bit rounding. `gemm16_reduce` handles split-K reduction.
- [`gemm.cu`](kernels/gemm.cu) uses `wmma m32n8k16` and register tiling for narrow matrices and deeper layers with few tokens. [`pack.py`](vdlss/pack.py) arranges operand B into fragments offline.
- [`tune.py`](vdlss/tune.py) measures kernel and tile choices for each fully connected layer inside a CUDA Graph using GPU events. It saves the results to [`gemm_tuning.json`](vdlss/gemm_tuning.json).

#### Fused attention and feed-forward networks (FFNs)

- [`win32.cu`](kernels/win32.cu) fuses local self-attention over 32-token windows with a streaming FFN. A single `__syncthreads()` lets both stages reuse 8 KB of shared memory. The kernel uses 95–96 registers without spilling.
- [`ffn.cu`](kernels/ffn.cu) uses multiple warps to load shared memory cooperatively and streams 32-channel tiles through `branch_expand` and `split_group`. This avoids spills to local memory for large groups.
- [`attn.cu`](kernels/attn.cu) and [`common.cuh`](kernels/common.cuh) implement four-way interleaved window and global attention, coalesced memory access in `gkv_prep`, FP16x2 softmax and E4M3 quantization helpers. They use Volta's native `HSET2`, `HADD2`, `HFMA2` and `HMUL2` instructions.

#### Frame processing and multi-pass controls

- [`frame.cu`](kernels/frame.cu) builds the 16-channel input from deterministic Gaussian noise, color, temporal history and the style, tone, structure and skin controls. It also scales edits and combines the changes from multiple inference passes. The ReShade add-on embeds the appearance kernels in the `.addon64` binary.
- [`shared.cu`](kernels/shared.cu) runs box-filter downsampling, HDR ↔ SDR mapping, motion accumulation and depth-based occlusion checks in GPU memory. It bilinearly upsamples the network's changes (the *delta*), composites them over the frame and draws the white split-screen divider and OSD. Supported formats include `BGRA8`, `RGBA8`, `R10G10B10A2`, `RGBA16F` and `R11G11B10F`.

### 2. C++ inference runtime (`native/vdlss.cpp`)

- The runtime resolves the CUDA Driver API through `LoadLibraryW("nvcuda.dll")` and [`cuda_api.h`](native/cuda_api.h). It needs no CUDA Toolkit at runtime.
- When you change inference resolution, `vd_select` captures the 31-block network's 160+ kernels in a **CUDA Graph** (`cuStreamBeginCapture_v2` → `cuGraphLaunch`). Replaying the graph reduces CPU scheduling overhead.
- `cuImportExternalMemory` and `cuImportExternalSemaphore` let D3D12 and CUDA share memory and synchronize on the GPU. A watchdog thread in [`d3d12_bridge.cpp`](native/d3d12_bridge.cpp) guards against queue deadlocks if a step fails.

### 3. HDR color pipeline (`kernels/shared.cu`)

The reference network takes display-referred SDR sRGB input. The GPU maps HDR into that range before inference and restores the original dynamic range when applying the delta. This keeps the network unchanged.

1. **Linearize and normalize.** For HDR10, decode ST.2084 and convert BT.2020 to BT.709. For scRGB, read the linear values directly. Normalize by the reference white level (203 nits by default, matching the game's paper white setting) so that white is `1.0` in linear light.
2. **Compress highlights.** Let `m` be the largest of the three color channels. Leave pixels with `m ≤ 0.75` unchanged. For brighter pixels, map the peak to $0.75 + 0.25 \cdot (1 - e^{-4(m - 0.75)})$ and scale all channels proportionally to preserve hue. Encode as sRGB and downsample for inference.
3. **Restore and write back.** Add the network's delta to the SDR image and decode to linear light. Reverse the highlight scaling, restore negative components outside the BT.709 gamut and encode as PQ / BT.2020 or scRGB. Where the delta is zero, the pipeline writes back the original bits.

At 4K output with `1920×1080` inference, HDR10 runs at 53.7 fps and SDR at 58.0 fps. PQ decoding and encoding add about 1.4 ms per frame.

### 4. ReShade add-on and session management (`native/addon.cpp`, `nr_session.cpp`, `d3d11_bridge.cpp`)

- **Shared D3D11 and D3D12 pipeline.** D3D12 uses the game's swap chain and command queue directly. For D3D11, [`d3d11_bridge.cpp`](native/d3d11_bridge.cpp) creates a D3D12 device on the same GPU and passes back buffer 0 through shared textures and fences. This requires `ID3D11Device5`, `ID3D11DeviceContext4` and a single-sample back buffer.
- **Three positions at Present.** Run NR before ReShade effects (`present`), after them (`reshade_finish_effects`), or immediately after [`VoltaDLSS5.fx`](native/VoltaDLSS5.fx), a marker that draws no pixels and can sit between any two effects. If you disable effects while playing, the add-on runs NR at `reshade_present` so it does not skip the frame.
- **Session management and ABI compatibility.** [`NrSession`](native/nr_session.h) loads the model in the background, selects the swap chain and validates the GPU LUID and color space. [`reshade_shim.h`](native/reshade_shim.h) handles differences between MSVC (ReShade) and llvm-mingw when returning structures by value.
- **Coexistence with the hook.** If `dlss5.exe` and `voltanr_hook.dll` already handle the game, the add-on stays idle to avoid processing the frame twice.

### 5. D3D12 upscaling adapters, motion and depth (`native/nr_scheduler.cpp`, `scene_apply.cpp`)

- **Upscaler inputs.** [`upscale_frame.h`](native/upscale_frame.h) collects render inputs, outputs, motion vectors and depth textures from OptiScaler (DLSS → XeSS, FSR or native 1:1 passthrough), native FSR (`volta_native_ffx.dll`) and native XeSS (`volta_native_xess.dll`). Nested calls on the same thread share a single scene record.
- **Before or after upscaling.** CUDA computes the NR delta at Present. On the next frame, [`scene_apply.cpp`](native/scene_apply.cpp) reprojects that delta onto the current scene using motion vectors and depth when available. Only the delta lags by one frame. The base image stays current, and HUD elements drawn after upscaling stay out of scene inference. Both positions support SDR and linear HDR, with pre-exposure mapping for `RGBA16F` and `R11G11B10F`.
- **Motion and occlusion.** The adapters support `RG16F` and `RG32F` motion vectors with jitter correction and single-sample depth in `R32_FLOAT`, `R32_TYPELESS`, `D32_FLOAT_S8X24_UINT` or `R32G8X24_TYPELESS`. Reprojection checks the center depth and four neighboring samples, then compares the original colors across frames to reduce artifacts at moving edges. It discards history if the inverse depth difference exceeds both 10% of the larger value and `1e-6`, if motion points outside the frame or if the camera resets.

### 6. Lightweight loader and COM vtable hook (`native/loader.cpp`, `hook.cpp`)

- **COM vtable hook.** The hook leaves the code sections of `dxgi.dll` and `D3D12Core.dll` untouched and uses no RWX trampolines. It supports the D3D12 Agility SDK and can sit below NVIDIA Streamline (`sl.interposer.dll`).
- **Dynamic graphics dependencies.** `voltanr_hook.dll` has no static imports from `d3d12.dll`, `dxgi.dll` or `nvcuda.dll`. When the global `WH_CBT` hook runs in an unrelated process, it returns immediately without initializing.
- **Command queue selection.** The hook captures the presentation queue from `CreateSwapChain*` and `ResizeBuffers1`. When attaching to a running game, it can also identify the queue from `ExecuteCommandLists` calls on the same device.
- **Communication and external ReShade loading.** The elevated loader and the game exchange settings and mirror logs through `Local\VoltaNRHookConfig`, which uses an SDDL security descriptor for communication across integrity levels ([`hook_ipc.h`](native/hook_ipc.h)). With `--reshade`, the loader uses `DIRECT` mode to load an external `ReShade64.asi`, keeping the ReShade files outside the game directory.

---

## Performance and accuracy

The benchmarks below used an NVIDIA Tesla V100-SXM2-32GB at 1530 MHz and 300 W with WDDM driver 582.99.

### 1. CUDA inference time and accuracy (`vdcli.exe`)

Median device times include upload and readback. The theoretical frame rates cover inference alone.

| Inference resolution | Network dimensions | Median time | Theoretical limit | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `640×360` | `640×384` | **3.7 ms** | ~270 fps | Default preset |
| `960×540` | `960×576` | **5.7 ms** | ~175 fps | Default preset |
| `1280×720` | `1344×768` | **8.5 ms** | ~118 fps | Default preset |
| `1600×900` | `1600×960` | **12.3 ms** | ~81 fps | Default preset |
| `1920×1080` | `1920×1088` | **15.9 ms** | ~63 fps | Default preset |
| `1024×576` | `1024×576` | **5.9 ms** | ~169 fps | Optional, 64-aligned, no mirror padding, exact 16:9 |
| `1152×640` | `1152×640` | **6.9 ms** | ~145 fps | Optional, 64-aligned, no mirror padding |
| `1280×704` | `1280×704` | **7.8 ms** | ~128 fps | Optional, 64-aligned, no mirror padding |
| `1600×896` | `1600×896` | **11.8 ms** | ~85 fps | Optional, 64-aligned, no mirror padding |

- **Reference accuracy.** At `640×360`, `test_engine.py small 640x360` measured **48.4 dB PSNR** and **0.9966** correlation against NVIDIA's reference output.
- **C++ and Python parity.** In `test_native.py small 1280x720` and the corresponding `1920x1080` test, **100.00% of pixels matched**. Maximum error was **0/255**.

### 2. D3D12 zero-copy bridge throughput (`fakegame12.exe`)

| Back buffer | Inference resolution | Measured frame rate | Matching pixels |
| :--- | :---: | :---: | :---: |
| `1920×1080` (`RGBA8` SDR) | `640×360` | **223.5 fps** | 100.0000% |
| `1920×1080` (`RGB10A2` SDR) | `960×540` | **164.5 fps** | 100.0000% |
| `1920×1080` (`RGB10A2` SDR) | `1280×720` | **122.0 fps** | 100.0000% |
| `3840×2160` (`BGRA8` SDR) | `1600×900` | **73.6 fps** | 100.0000% |
| `3840×2160` (`RGB10A2` SDR) | `1920×1080` | **58.0 fps** | 100.0000% |
| `3840×2160` (`RGB10A2` HDR10) | `1920×1080` | **53.7 fps** | 100.0000% |

### 3. In-game results at 4K

The games ran at `3840×2160` with a `DXGI_FORMAT_R10G10B10A2_UNORM` back buffer. Each entry gives the inference resolution, network time and, where measured, the game's frame rate.

| Game | Integration | Network time and 4K frame rate |
| :--- | :--- | :--- |
| **The Last of Us Part I** | ReShade 6.8.0 (native FSR, DLSS via OptiScaler with XeSS or native 1:1 passthrough, NR before and after upscaling) and `dlss5.exe --mode hook` | `1280×720` · 8.0 ms / **42–46 fps**<br/>`1600×900` · 11.7 ms / **35–38 fps**<br/>`1920×1080` · 14.8 ms / **28–32 fps** |
| **Silver Palace** | `dlss5.exe` (`DIRECT`) and external ReShade injection | `640×360` · 4.1 ms / **52–61 fps**<br/>`1280×720` · 8.0 ms / **40–52 fps** (**48–64.5 fps** with `reuse 1/2–1/3`)<br/>`1920×1080` · 14.8 ms / **33.5–47 fps** |
| **Neverness to Everness** | `dlss5.exe` (`DIRECT`) and external ReShade injection | `960×540` · 5.9 ms<br/>`1280×720` · 8.0 ms / **30–47 fps**<br/>`1600×900` · 11.7 ms / **36–37 fps** (`reuse 1/2`)<br/>`1920×1080` · 14.8 ms / **34.5–37.5 fps** (`reuse 1/2–1/3`) |

---

## Quick start

### Prerequisites

1. **System.** Use Windows 10 or 11 x64, an NVIDIA Volta (`sm_70`) GPU such as a Tesla V100 or Titan V, and the official WDDM driver.
2. **GPU selection.** If another GPU drives your display and the V100 has no display output, open **Settings → System → Display → Graphics** in Windows. Set the game's main executable to **High performance (Tesla V100)**. You can also review or run [`scripts/setup_v100_gpu.ps1`](scripts/setup_v100_gpu.ps1). Use `-Undo` to revert the change.
3. **Model pack.** The repository contains no proprietary model weights. If you need `vdlss_small.pack`, follow the [local model pack guide](docs/ModelTool.en.md) or use `Volta-Setup.exe` or `vdlss/export.py` with your own 31-block Small logical weights. The offline one-click package already contains the pack.
4. **HDR.** You can leave SDR, HDR10 or scRGB enabled in the game. For HDR, set **HDR white** to the game's paper white level (203 nits by default). HLG is unsupported.

> Use in-process integrations only with single-player games that allow mods. See the [disclaimer](#disclaimer-and-license).

### Option 1. ReShade add-on for D3D11 and D3D12 (recommended)

**Installing from a release**

1. Close the game, extract the entire ZIP and run `Volta-Setup.exe`.
2. Select the game executable that renders the frames. With the standard package, select your own Small weights or model pack. The offline one-click package includes the model and runtimes.
3. Leave **Automatic** selected and click **Install**. The preview lists compatible DLSS, native FSR and native XeSS components. If setup needs to change any original upscaler DLLs, it shows the paths and backup directory and asks for confirmation each time.

**Installing from a source checkout**

Run the first command from the repository root to preview the changes. If the preview prints `--approve <hash>`, review the file list and append that option and its value to the second command. See [Installing from the source tree](docs/ReShade.en.md#installing-from-the-source-tree) for details.

```powershell
.\tools\venv\Scripts\python.exe tools/install_reshade.py "D:\Games\Example\Game.exe" --dry-run
.\tools\venv\Scripts\python.exe tools/install_reshade.py "D:\Games\Example\Game.exe"
```

**In the game**

Press `Home` and open the **Volta DLSS 5** tab. Under **View**, choose **NR**, **Original** or **Split**. You can change **NR resolution**, **Game input** and **NR position** while playing. Place NR before or after upscaling, before or after effects, or at a custom marker.

Adjust **NR strength**, **NR style**, **NR local tone**, **NR structure**, **NR Skin**, **NR Passes** (1–4), **Edit Strength**, **Multi-Pass Delta** and **HDR white** in the panel. See the [ReShade guide](docs/ReShade.en.md) for installation, per-pass controls and `ReShade.ini` settings, and the [D3D12 adapter guide](docs/UpscaleAdapters.en.md) for upscaler integration.

### Option 2. D3D12 loader with no changes to the game directory

The default build directory is `build/native/`. The loader looks for `vdlss_small.pack` beside the executable or at `build/packs/vdlss_small.pack`.

**1. Use `voltanr_hook.dll` for a lightweight hook and OSD**

```powershell
# Game presets use DIRECT mode. Wait for the official launcher to start the game and follow the log.
.\build\native\dlss5.exe --elevate --game sp --size 1280x720 --stats --timeout 300 --follow
.\build\native\dlss5.exe --elevate --game nte --size 1280x720 --stats --timeout 300 --follow

# For other D3D12 single-player games, run in HOOK mode before launch or attach while the game is running.
.\build\native\dlss5.exe --mode hook --target YourGame.exe --size 1280x720 --stats --follow

# Use DIRECT mode at process startup.
.\build\native\dlss5.exe --mode direct --delay 500 --target YourGame.exe --size 1280x720 --stats --follow
```

**2. Load ReShade and `volta-dlss5.addon64` externally for the full panel**

Rename `ReShade64.dll` to `ReShade64.asi` and put it in a separate folder outside the game directory with `volta-dlss5.addon64`, `vdlss_small.pack` and `ReShade.ini`. Use `--reshade` to load it when the game starts.

```powershell
.\build\native\dlss5.exe --elevate --game sp --reshade "D:\Volta-Data\ReShade64.asi" --timeout 300
```

> [`tools/package_inject_packs.py`](tools/package_inject_packs.py) builds standalone graphical launchers for Silver Palace and Neverness to Everness. See [Building the installer and release archives](#3-building-the-installer-and-release-archives).

**3. Load `voltanr_hook.dll` with a third-party injector**

An external injector such as XXMI-Launcher's Extra Libraries feature can load `voltanr_hook.dll` without `dlss5.exe`. To override the defaults, place an optional `voltanr_hook.ini` next to the DLL.

```ini
[VoltaNR]
pack=..\packs\vdlss_small.pack
width=1280
height=720
reuse=0
enabled=1
stats=1
intensity=1.0
temporal=zero
init_delay_ms=500
hdr10=0
hdr_white=203
```

### Option 3. Desktop capture overlay without injection

Choose the overlay to keep all modules outside the game process. Run the game in a borderless window with SDR output.

```powershell
.\build\native\voltanr.exe --elevate --size 1280x720 --smooth --stats
```

The `scripts/` directory also includes three batch file presets (`Start_DLSS5_*.bat`).

---

## Command-line options and hotkeys

### Main `dlss5.exe` options

| Option | Description |
| :--- | :--- |
| `--game nte\|sp` | Use the preset for `HTGame.exe` (`nte`) or `SilverPalaceClient-Win64-Shipping.exe` (`sp`). Both default to `DIRECT` mode with a `500 ms` delay. |
| `--target <name.exe>` | Specify a target process by executable name. Repeat for multiple targets. |
| `--mode hook\|direct` | Select `hook` (`SetWindowsHookExW`, the default) or `direct` (`CreateRemoteThread`). |
| `--launch <path\|auto>` | Launch the game from the loader. Omit this option to wait for a manual launch or the official launcher. |
| `--shell` / `--suspended` / `--parent <exe>` | Launch with `ShellExecuteW`, start with the process suspended for early loading, or specify a different parent process, respectively. |
| `--delay <ms>` | Wait this many milliseconds after injection before installing the D3D12 vtable hook. Defaults to `0`. |
| `--timeout <s>` | Wait up to this many seconds for the target process to appear or injection to finish. Defaults to `60`. |
| `--elevate` / `--no-window` | Request elevation through UAC and mirror the log. Use `--no-window` to hide the elevated child window. |
| `--follow` / `--no-wait-ready` | Keep following the log after injection, or exit immediately without waiting for the engine to be ready. |
| `--dll <path>` | Set the path to `voltanr_hook.dll`. The default location is beside the loader. |
| `--reshade <path>` | Load an external ReShade module in `DIRECT` mode. Use a name such as `ReShade64.asi`. The loader rejects `dxgi.dll`, `d3d12.dll` and `ReShade64.dll`. |
| `--pack <file>` / `--log <file>` | Set the model pack path or log file path. |
| `--size <WxH>` / `--max-height <n>` | Fix the inference resolution or cap the height for automatic selection. The default cap is `1080`. |
| `--style <name\|val>` | Set the rendering style to `standard` (default), `natural`, `cinematic` or a normalized floating-point value. |
| `--tone <v>` / `--structure <v>` / `--intensity <v>` | Adjust local tone, structure and overall blend strength. Each defaults to `1.0`. |
| `--temporal zero\|off` | Use history with zero motion (`zero`, the default) or process each frame independently (`off`). |
| `--reuse <n>` | Reuse the delta for `n` frames after each full inference. `0` runs every frame (1/1, default), `1` every second frame (1/2) and `2` every third frame (1/3). |
| `--hdr auto\|hdr10` / `--hdr-white <nits>` | Detect HDR automatically or use `hdr10` to treat a 10-bit back buffer as HDR10. Set reference white in nits (default `203`). |
| `--split` / `--stats` / `--start-disabled` / `--fixed-noise` / `--spin` | Start in split view, show the OSD, start with NR off, fix the noise pattern or use CUDA spin scheduling. |
| `--dump <dir>` / `--dump-frame <n>` | Set the diagnostic dump directory and the frame number to capture automatically. |

### In-game hotkeys

Hotkeys work while the game window is in the foreground. Hold `Ctrl+Alt` and press the function key shown below.

| Hotkey | Action | ReShade add-on | `voltanr_hook.dll` | `voltanr.exe` |
| :--- | :--- | :---: | :---: | :---: |
| `Ctrl+Alt+F10` | Toggle DLSS 5. When off, inference uses no GPU time. | Yes | Yes | Yes |
| `Ctrl+Alt+F11` | Toggle split view with the original on the left and DLSS 5 on the right. | Yes | Yes | Yes |
| `Ctrl+Alt+F7` | Toggle the performance OSD. | Yes | Yes | Yes |
| `Ctrl+Alt+F6` | Save a diagnostic frame with the original, result, working input and `delta.r10`. | Yes | Yes | Yes |
| `Ctrl+Alt+F8` | Cycle through inference resolutions. | Use the panel | Yes | Yes |
| `Ctrl+Alt+F4` | Cycle through Standard, Natural and Cinematic styles. | Use the panel | Yes | Yes |
| `Ctrl+Alt+F5` | Cycle through reuse intervals (`1/1` → `1/2` → `1/3`). The desktop overlay switches between Smooth and Exact. | Use the panel | Yes | Yes |
| `Ctrl+Alt+F9` | Exit the desktop overlay. | — | — | Yes |

The add-on's hotkeys also work while the ReShade interface is open. By default, ReShade saves diagnostic frames to `volta-dlss5-dump\frameNNN` beside the add-on. The default for `voltanr_hook.dll` is `dump12_hook\frameNNN`.

---

## Building, packaging and testing

The source tree excludes proprietary weights, third-party toolchain archives and build outputs (see [`.gitignore`](.gitignore)). For a full local build, prepare the following files and directories and run the PowerShell commands from the repository root.

| Path | Required contents |
| :--- | :--- |
| `tools/llvm-mingw/` | Clang/MinGW-w64 x64 toolchain |
| `tools/cuda/root/` | CUDA 12.4 headers and `ptxas` |
| `tools/venv/` | Python virtual environment with PyTorch, CuPy, NumPy and `safetensors` |
| `models/weights/dlssnr-small-weights-logical.safetensors` | Your own logical weights for the 31-block Small model |

### 1. Building native C++ targets

```powershell
# Download the ReShade 6.8.0 and Dear ImGui 1.92.5 headers and test ReShade64.dll. Verify SHA-256 hashes.
.\tools\venv\Scripts\python.exe .\tools\fetch_reshade_sdk.py

# Build all native targets, or specify one or more target names.
.\tools\venv\Scripts\python.exe .\tools\build_native.py
```

By default, `build_native.py` writes the binaries to `build/native/`.

- **Core and loaders** — `vdcli.exe`, `voltanr.exe`, `dlss5.exe` and `voltanr_hook.dll`.
- **ReShade and model tools** — `volta-dlss5.addon64`, a copy of `VoltaDLSS5.fx`, the diagnostic build `volta-trace.addon64` and `model_tool.exe`.
- **D3D12 upscaling adapters** — `volta_fsr.dll`, `volta_native_ffx.dll`, `volta_xess_provider.dll`, `volta_native_xess.dll`, `volta_xess.dll`, `volta_ngx.dll`, `volta_fsr2.dll` and `volta_fsr3.dll`.
- **Test hosts and unit tests** — `fakegame.exe`, `fakegame11.exe`, `fakegame12.exe`, `volta-test-capture.addon64`, `test_fsr_backend.dll`, `test_ngx_backend.dll`, `test_nr_look.exe`, `test_nr_scheduler.exe`, `test_scene_apply.exe` and `test_temporal_stability.exe`.

> If `tools/reshade-sdk` is missing, `build_native.py` skips `addon`, `addon_trace` and `addon_capture`. The `addon`, `addon_trace` and `test_nr_look` targets use NVRTC and `ptxas` to compile the `sm_70` appearance kernels from `kernels/frame.cu` and embed them in the binaries. Running those binaries requires neither compiler.

### 2. Tuning GEMM, exporting packs and generating a weight-free template

```powershell
# Optionally retune GEMM for the current GPU and update vdlss/gemm_tuning.json.
.\tools\venv\Scripts\python.exe .\tools\tune_gemm.py small 1920x1080 1600x900 1280x720 960x540 640x360

# Export the single-file pack to build/packs/vdlss_small.pack.
.\tools\venv\Scripts\python.exe .\vdlss\export.py small 1920x1080 1600x900 1280x720 960x540 640x360

# Refresh only the shared.cu HDR, motion and depth kernels. Keep the weights and execution plans.
.\tools\venv\Scripts\python.exe -m vdlss.export small --refresh-shared

# Build the weight-free template in build/native/vdlss_small.vdt from the reference pack, logical weights and build/ptx/*.cubin.
.\tools\venv\Scripts\python.exe .\tools\model_template.py
```

#### Network alignment

[`frame.py`](vdlss/frame.py) defines how the requested frame dimensions map to network dimensions.

- `network_extent` rounds each dimension up to a multiple of 64. If both rounded dimensions are multiples of 256, it adds another 64 pixels to the width. This leaves padding tokens in the 1/64-scale global attention grid. For example, `1280×720` runs at `1344×768`.
- The default network dimensions for `1920×1080` and `1600×900` are `1920×1088` and `1600×960`. Export with `--vendor-extent` to use 128-pixel alignment instead (`1920×1152` and `1600×1024`). This increases the area by about 6% and gives V100 inference times of about 16.5 ms and 12.7 ms, respectively.
- The exporter accepts arbitrary resolutions. Sizes such as `1600×896`, `1280×704`, `1152×640` and `1024×576` already align to 64 pixels and need no mirror padding. [`gemm_tuning.json`](vdlss/gemm_tuning.json) includes tuned GEMM settings for these sizes.

### 3. Building the installer and release archives

```powershell
# Create the packaging environment with Windows x64 Python 3.12 and Tcl/Tk.
.\tools\venv\Scripts\python.exe -m venv .\build\setup-venv
.\build\setup-venv\Scripts\python.exe -m pip install pyinstaller==6.22.3 py7zr==1.1.4 pefile==2024.8.26

# Build Volta-Setup.exe and build/Volta-DLSS5-ReShade.zip without model weights or third-party game runtimes.
.\tools\venv\Scripts\python.exe .\tools\package_addon.py
```

You can also build offline archives for personal use. The source repository excludes these packages.

- Pass `--one-click` to also build `build/Volta-DLSS5-ReShade-OneClick.zip`. This requires `build/packs/vdlss_small.pack` and `build/optiscaler-pinned/` on the local system.
- Pass `--inject-one-click` or run `tools/package_inject_packs.py` directly to build standalone offline packages with graphical launchers for Silver Palace and Neverness to Everness (`Volta-DLSS5-SilverPalace-OneClick.zip` and `Volta-DLSS5-NTE-OneClick.zip`).

### 4. Automated tests and regression suites

```powershell
# 1. Compare the Python engine and multi-frame pipeline with the reference output.
.\tools\venv\Scripts\python.exe .\tools\test_engine.py small 640x360
.\tools\venv\Scripts\python.exe .\tools\test_frame.py small 640x360 4

# 2. Check C++ and Python pixel parity, multi-pass appearance and temporal stability.
.\tools\venv\Scripts\python.exe .\tools\test_native.py small 1920x1080
.\build\native\test_nr_look.exe .\build\packs\vdlss_small.pack
.\build\native\test_temporal_stability.exe .\build\packs\vdlss_small.pack

# 3. Test the D3D12 ↔ CUDA zero-copy bridge with SDR, HDR10, scRGB and split view.
.\tools\venv\Scripts\python.exe .\tools\test_bridge.py

# 4. Check voltanr_hook.dll PE imports and test HOOK, DIRECT, live attachment and suspended startup.
.\tools\venv\Scripts\python.exe .\tools\test_hook.py

# 5. Run the ReShade add-on suite for D3D11 and D3D12. Omit --no-hotkeys to test foreground hotkeys.
.\tools\venv\Scripts\python.exe .\tools\test_addon.py --api 11 --no-hotkeys
.\tools\venv\Scripts\python.exe .\tools\test_addon.py --api 12 --no-hotkeys
.\tools\venv\Scripts\python.exe .\tools\test_addon.py --look-only --screenshots .\build\native\ui_check

# 6. Test motion fields, depth reprojection, intermittent submissions and the mock FFX backend.
.\tools\venv\Scripts\python.exe .\tools\test_motion.py
.\tools\venv\Scripts\python.exe .\tools\test_fsr.py
.\tools\venv\Scripts\python.exe .\tools\test_intermittent.py
.\build\native\test_nr_scheduler.exe
.\build\native\test_scene_apply.exe

# 7. Check adapter ABIs, the native XeSS export table and model conversion.
.\tools\venv\Scripts\python.exe .\tools\test_upscale_adapters.py
.\tools\venv\Scripts\python.exe .\tools\test_model_tool.py
.\build\setup-venv\Scripts\python.exe .\tools\test_native_xess.py

# 8. Test real D3D12 upscaling libraries end to end. Supply absolute paths to trusted local DLLs.
.\tools\venv\Scripts\python.exe .\tools\test_fsr_real.py "C:\path\to\amd_fidelityfx_dx12.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py "C:\path\to\amd_fidelityfx_dx12.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py --xess "C:\path\to\libxess.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py --ngx "C:\path\to\amd_fidelityfx_dx12.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py --ngx --xess "C:\path\to\libxess.dll"

# 9. Test the installer, download verification, offline archives and external injection bundles. Build the relevant ZIPs first.
.\build\setup-venv\Scripts\python.exe -m unittest discover -s tools -p "test_install*.py"
.\build\setup-venv\Scripts\python.exe -m unittest .\tools\test_inject_packs.py
```

#### Diagnostic frames and traces

- Press `Ctrl+Alt+F6` in the game, then run `.\tools\venv\Scripts\python.exe .\tools\check_shared_dump.py <dump_dir>` to measure compositing error and export PNGs. When motion vectors are active, the dump includes `motion.f32`. It stores two float32 values per pixel for the accumulated UV offset, with `(2, 2)` marking invalid positions.
- The diagnostic add-on `volta-trace.addon64` is separate from release packages. To record a trace, set `TraceFrames` (maximum `60000`) and `TracePixels=1` under `[VOLTA-DLSS5]` in `ReShade.ini`. The add-on writes the trace to `DumpDir`. Use `tools/analyze_frame_trace.py <DumpDir> --group segment` to analyze it by segment.

---

## Repository layout

```text
Volta-DLSS5/
├── docs/                           # User and technical guides in Chinese (.md) and English (.en.md)
│   ├── ReShade.en.md               # ReShade, graphical installer and appearance controls
│   ├── UpscaleAdapters.en.md       # D3D12 adapters and OptiScaler integration
│   └── ModelTool.en.md             # Local Small model pack creation without Python
├── kernels/                        # Handwritten CUDA kernels for Volta sm_70
│   ├── common.cuh                  # FP16x2 softmax, E4M3 and gated activation helpers
│   ├── gemm16.cu                   # Tiled wmma m16n16k16 GEMM with prefetch and split-K reduction
│   ├── gemm.cu                     # wmma m32n8k16 GEMM with prepacked weights
│   ├── win32.cu                    # Fused 32-token window attention and streaming FFN
│   ├── ffn.cu                      # Shared-memory cooperation in branch_expand and split_group
│   ├── attn.cu                     # Window and global attention, coalesced gkv_prep
│   ├── frame.cu                    # Frame processing, temporal features, noise and multi-pass controls
│   ├── resample.cu                 # Image resizing
│   └── shared.cu                   # Zero-copy sampling, HDR, reprojection, delta compositing and OSD
├── vdlss/                          # Python engine, PTX compilation, GEMM tuning and model packing
│   ├── engine.py                   # 31-block network graph and GPU memory pool planning
│   ├── export.py                   # Single .pack export with cubins, weights and resolution-specific plans
│   ├── pack.py                     # Volta WMMA operand B weight layout
│   ├── tune.py                     # GEMM benchmarking and tuning inside CUDA Graphs
│   ├── gemm_tuning.json            # Tesla V100 tuning results
│   ├── build.py / cuenv.py         # NVRTC and ptxas compilation, local CUDA discovery
│   └── frame.py / refcap.py        # Frame pipeline and reference capture
├── native/                         # C++ runtime, add-ons, adapters, loaders and test hosts
│   ├── vdlss.h / vdlss.cpp         # CUDA Driver API and CUDA Graph inference runtime
│   ├── cuda_api.h / .cpp           # Dynamic loading of nvcuda.dll
│   ├── d3d12_bridge.h / .cpp       # D3D12 zero-copy bridge with shared heaps, fences and watchdog
│   ├── d3d11_bridge.h / .cpp       # D3D11 shared textures and D3D12 interop
│   ├── addon.cpp / VoltaDLSS5.fx   # ReShade add-on, panel and marker effect
│   ├── nr_session.h / .cpp         # Shared session layer for loading, swap chains and status
│   ├── nr_scheduler.h / .cpp       # D3D12 scheduling, queue checks and single-frame scene history
│   ├── scene_apply.h / .cpp        # Delta reprojection and depth rejection in D3D12 compute shaders
│   ├── motion_feed.h / .cpp        # Motion and depth snapshots, command submission tracking
│   ├── volta_*.cpp                 # FFX, native FSR, native XeSS, XeSS provider, NGX, FSR2 and FSR3 adapters
│   ├── hook.cpp / loader.cpp       # voltanr_hook.dll and dlss5.exe (HOOK, DIRECT and --reshade)
│   ├── hook_ipc.h                  # Shared memory and events across integrity levels
│   ├── model_tool.cpp              # Standalone CPU converter for Small model packs
│   ├── reshade_shim.h              # ReShade and ImGui headers, MSVC and MinGW ABI compatibility
│   ├── voltanr.cpp / vdcli.cpp     # Desktop capture overlay and offline benchmark CLI
│   └── fakegame*.cpp / test_*      # D3D11 and D3D12 test hosts and native unit tests
├── tools/                          # Build, installation, packaging and test scripts
│   ├── build_native.py             # Native C++ targets and embedded appearance kernels
│   ├── fetch_reshade_sdk.py        # ReShade and Dear ImGui SDK downloads and SHA-256 verification
│   ├── model_template.py           # Weight-free vdlss_small.vdt template generator
│   ├── install_reshade.py          # CLI for installing, checking, repairing and removing ReShade and adapters
│   ├── build_installer.py / installer_*.py         # Volta-Setup.exe graphical installer
│   ├── build_inject_launchers.py / inject_*.py     # Standalone DX12 launchers
│   ├── package_addon.py / package_inject_packs.py  # Release and offline archives
│   └── test_*.py / check_*.py / analyze_*.py       # Accuracy, bridge, add-on, upscaling and installer tests
└── scripts/
    ├── setup_v100_gpu.ps1          # Windows high-performance GPU preference for V100
    └── Start_DLSS5_*.bat           # Launch presets for the voltanr.exe overlay
```

---

## Limitations and troubleshooting

- **The game is running on another GPU.** If the log shows `ignoring swapchain on non-CUDA adapter` or the panel says **Game is on another GPU**, open **Settings → System → Display → Graphics** in Windows. Set the game's main executable to **High performance (Tesla V100)** and restart the game.
- **HDR looks too bright, too dark or discolored.** HDR10 requires a swap chain that declares PQ / BT.2020 correctly. scRGB uses `RGBA16F`. Check that the panel detects the right color space and that **HDR white** matches the game's paper white setting. HLG is unsupported.
- **`DIRECT` mode reports `VirtualAllocEx failed (error 5)`.** DRM or process mitigation policies may prevent cross-process memory allocation during startup. In games that permit mods, the ReShade add-on or `--mode hook` may be compatible. Hook mode supports both starting before the game and attaching while it runs.
- **The effect lags during camera movement.** D3D11, the `dlss5.exe` hook and D3D12 scenes without compatible motion input use zero-motion history. At Present, reusing the delta for two or three frames (`1/2` or `1/3`) can cause visible lag during fast camera turns. Switch back to running inference every frame.
- **OSD timings under WDDM.** In some games and reuse modes, WDDM interleaves D3D12 rendering with CUDA inference. The OSD's `ms` reading can include time spent rendering even when the network time is unchanged. The actual frame rate can therefore be higher than the timing suggests.
- **Graphics API and feature support.** In-process integration supports D3D11 and D3D12 on Windows x64. Vulkan, HLG, multisampled D3D11 back buffers and concurrent game frame generation are unsupported. Frame generation can prevent reliable matching of scenes and motion vectors. Disable it when using NR before or after upscaling.

---

## Disclaimer and license

The in-process components (`volta-dlss5.addon64`, `dlss5.exe`, `voltanr_hook.dll` and the upscaling adapters) are intended for technical research and local single-player games that allow mods. Online games with anti-cheat systems may block DLL injection or unsigned ReShade add-ons and may restrict your account. You are responsible for assessing these risks. This repository contains no proprietary NVIDIA binaries or model weights.

The project's source code is available under the [MIT License](LICENSE).
