# D3D12 upscaling adapters and OptiScaler integration

[简体中文](UpscaleAdapters.md) | **English**

The Volta DLSS 5 D3D12 adapters capture scene color, motion vectors, and depth textures when a game calls DLSS, FSR, or XeSS. Neural rendering (NR) can then **reuse frame history with motion compensation and depth-based occlusion checks** and **process the scene before or after upscaling**. Use these adapters only in single-player games that allow add-ons and mods.

The [graphical installer](ReShade.en.md#installing-with-volta-setup) and the deployment script in the source tree can set up DLSS, native FSR, and native XeSS together. The add-on follows whichever API the game calls. Copying `volta-dlss5.addon64` alone does not install the adapters or OptiScaler.

---

## Contents

- [Automatic detection and original game libraries](#automatic-detection-and-original-game-libraries)
- [Switching upscalers in game](#switching-upscalers-in-game)
- [OptiScaler integration and DLSS output](#optiscaler-integration-and-dlss-output)
  - [Choosing the DLSS output](#choosing-the-dlss-output)
  - [Using an existing OptiScaler installation](#using-an-existing-optiscaler-installation)
- [Installing standalone adapters manually](#installing-standalone-adapters-manually)
- [D3D12 requirements and troubleshooting](#d3d12-requirements-and-troubleshooting)
- [API references and test coverage](#api-references-and-test-coverage)

---

## Automatic detection and original game libraries

In **Automatic** mode, the installer scans the game executable's directory and its subdirectories. If the executable is in `Binaries\Win64`, the installer also scans the `Plugins` directories of both the project and the engine. It skips backups, backend directories, OptiScaler, and 32-bit directories.

| In-game option | Detected files | Integration |
| :--- | :--- | :--- |
| **DLSS** | `nvngx_dlss.dll` or `sl.dlss.dll` | Configures OptiScaler to accept only DLSS input and use XeSS for upscaling by default. **The game's original DLSS libraries stay intact.** |
| **Native FSR** | AMD D3D12 `amd_fidelityfx_dx12.dll` (`1.0` / `1.1`) or `amd_fidelityfx_upscaler_dx12.dll` (`3.1` / `4.0` / `4.1`) | Forwards calls through `volta_native_ffx.dll` to the game's AMD runtime. |
| **Native XeSS** | Intel `libxess.dll` (`2.0`) | Forwards calls through `volta_native_xess.dll` to the game's XeSS-SR runtime. All 72 exports match by name and ordinal. |

### Compatibility checks

The installer reads the target DLL's Windows Portable Executable (PE) metadata without loading or running game code. It checks the following items.

1. The file is an x64 DLL.
2. The vendor (`CompanyName`), product (`ProductName`), and major and minor file version numbers match the expected values.
3. **Every exported function name and ordinal** matches the corresponding adapter exactly.

The installer explicitly excludes the loader `amd_fidelityfx_loader_dx12.dll`. Automatic detection also excludes statically linked upscalers, frame generation libraries, and standalone D3D11 XeSS libraries. The installer leaves any DLL that fails a check untouched.

### Backups and confirmation

Whenever the installer needs to integrate, update, or restore a game's original FSR or XeSS libraries, it lists the affected paths and the backup directory and asks for confirmation. The default is **No, cancel**. If you approve, the installer backs up the original files to `%LOCALAPPDATA%\Volta-DLSS5\reshade-backups`. It then places a copy of each original in `backend/volta_fsr_backend.dll` or `backend/volta_xess_backend.dll` relative to the original DLL's directory. Finally, it installs the matching adapter at the original path.

The installer stops if it finds a conflicting file in the backend directory, if a game update has modified a managed library, or if a backup fails verification. Review the [Check and repair report](ReShade.en.md#check-and-repair) before proceeding. Do not overwrite conflicting files manually.

---

## Switching upscalers in game

1. In the ReShade panel, leave **Game input**, **NR position**, and **Model history** set to **Auto** (`Route=0`, `Position=5`, `Temporal=2`).
2. In the game's graphics settings, choose an upscaler listed in the installation preview. If the game supports switching on the fly, the add-on follows the new API and rebuilds frame history. Restart the game if prompted.
3. To use OptiScaler, choose **DLSS** in the game. Changes to **DLSS output** in the panel take effect after restarting the game and leave native FSR and XeSS unaffected.
4. When DLSS is off, you can still use any native FSR or XeSS integration you installed. To process only the final frame at Present, choose **Present only** in the installer or set **Game input** to `Universal Present` in the panel.

---

## OptiScaler integration and DLSS output

These instructions apply to the [OptiScaler 10 preview with custom provider support](https://github.com/optiscaler/OptiScaler/blob/ce7aba6e9f4404689314e3dffe866806b3f44e5d/OptiScaler/misc/CustomProviders.h). This repository pins and verifies version `v10.0.0-pre1_20261217_ce7aba6e`.

### Choosing the DLSS output

If you used `Volta-Setup.exe` or `install_reshade.py` to route DLSS through OptiScaler, the panel is ready to use. Press `Home`, set **Game input** to **Auto** or **DLSS**, then choose **DLSS output**. Restart the game after changing the output.

For a manual installation, complete these steps first to enable the same controls.

1. Place `OptiScaler.ini` alongside `volta-dlss5.addon64`. Configure `[Inputs]` to accept only DLSS.
   ```ini
   [Inputs]
   EnableDlssInputs=true
   EnableXeSSInputs=false
   EnableFsr2Inputs=false
   EnableFsr3Inputs=false
   EnableFfxInputs=false
   ```
   Make sure `[Libraries]` does not redirect the game's other upscaling libraries, so native FSR and XeSS can use their own adapters.
2. Install the XeSS and FSR providers using the layout below. Copy `optional/OptiScaler/XeSS/volta_xess_provider.dll` from the standard package to `OptiScaler/libxess.dll`. Put your own copies of Intel's original `libxess.dll` and AMD's original `amd_fidelityfx_upscaler_dx12.dll` in the respective `backend/` subdirectories, using the filenames shown.
   ```text
   volta-dlss5.addon64
   OptiScaler.ini
   OptiScaler/
     libxess.dll                                       (from optional/OptiScaler/XeSS/volta_xess_provider.dll)
     backend/volta_xess_backend.dll                    (your Intel libxess.dll)
     custom/VoltaFSR/ffx/volta_fsr.dll                 (from optional/OptiScaler/custom/VoltaFSR/ffx/)
     custom/VoltaFSR/ffx/backend/volta_fsr_backend.dll (your AMD amd_fidelityfx_upscaler_dx12.dll)
     volta_output.ini                                  (created by setup or on the first manual output change in the panel)
   ```
3. In `OptiScaler.ini`, set `XeSSPath` under `[Libraries]` to the absolute path of `OptiScaler/libxess.dll`. Set `Dx12Upscaler=xess` under `[Upscalers]`. Disable custom quality ratio overrides and secondary output scaling.
4. Enable both options under `[VOLTA-DLSS5]` in `ReShade.ini`.
   ```ini
   OptiScalerDlssOnly=1
   ManageDlssOutput=1
   ```
   - `OptiScalerDlssOnly=1` associates internal backend calls with DLSS input when OptiScaler accepts only DLSS.
   - `ManageDlssOutput=1` allows the panel to read and write `Dx12Upscaler`, `UpscaleRatioOverrideEnabled`, `UpscaleRatioOverrideValue`, and `volta_output.ini`.

| Panel option | Behavior |
| :--- | :--- |
| **Off** | Requests 1:1 rendering at the target resolution. **Native 1:1** passthrough requires matching input and output dimensions and textures that support a direct copy. It retains motion vectors and NR, with no XeSS reconstruction or temporal anti-aliasing. If these conditions are unmet, the add-on falls back to XeSS and displays a notice in the panel. |
| **FSR** | The game controls the render resolution. OptiScaler calls the AMD FFX backend through `VoltaFSR` to upscale the scene. |
| **XeSS** | The game controls the render resolution. OptiScaler calls the Intel XeSS backend through the XeSS provider to upscale the scene. |

> Keep the XeSS provider and backend installed even with **Off** selected. They handle context creation, capability queries, and fallback for frames that cannot pass through at 1:1. Passthrough skips temporal anti-aliasing (TAA), so fine details may shimmer if the game keeps jittering samples. To use the game's own TAA, enable it in the game and use Present mode. **NR resolution** controls only the inference resolution and is independent of the upscaling ratio.

### Using an existing OptiScaler installation

If the game already has an OptiScaler configuration, back it up and choose the provider that matches your backend.

- **XeSS backend** — Use `optional/OptiScaler/XeSS/volta_xess_provider.dll` and place `volta_xess_backend.dll` in a `backend/` subdirectory alongside the provider. In `OptiScaler.ini`, set `XeSSPath` under `[Libraries]` to the provider's full path. This provider reports only the backend so that the panel does not mistake OptiScaler's internal XeSS calls for game input.
- **FSR backend** — Copy `optional/OptiScaler/custom/VoltaFSR` into OptiScaler's `custom` directory. Copy `amd_fidelityfx_upscaler_dx12.dll` to `custom/VoltaFSR/ffx/backend/` as `volta_fsr_backend.dll`. Set `Dx12Upscaler=VoltaFSR` under `[Upscalers]`.
- **Outer NGX adapter** — If the host explicitly lets you set the NGX runtime path, configure it to load `optional/NGX/volta_ngx.dll`. Put `OptiScaler.dll` under its original name in the adapter's `backend/` directory along with its configuration and dependencies. Never point OptiScaler back to the same NGX adapter or use `nvngx_dlss.dll` as the NGX runtime.

When the outer NGX adapter and inner upscaling provider make nested calls on the same thread and command list with matching input dimensions, the panel can identify both the game's input (such as `DLSS`) and the actual backend (such as `XeSS`). Depth from the inner provider is available for frame history and post-upscale processing. It arrives too late for pre-upscale processing that has already run.

---

## Installing standalone adapters manually

If the host (a game plug-in system, an external tool, or your own renderer) lets you specify the full path to an upscaling DLL, choose the corresponding adapter from `optional/` in the standard release package. Keep the game's original files. Place a copy of the original library in the `backend/` subdirectory next to the adapter, using the name in the table. Adapters always resolve `backend/` relative to their own directory. Never use an adapter as its own backend.

| Host D3D12 API | Adapter under `optional/` | Backend copy under `backend/` |
| :--- | :--- | :--- |
| AMD FidelityFX API (`ffxDispatch`) | `NativeFFX/volta_native_ffx.dll` | `backend/volta_fsr_backend.dll` (usually a copy of `amd_fidelityfx_upscaler_dx12.dll`) |
| Intel XeSS-SR (`xessD3D12Execute`) | `XeSS/volta_xess.dll` | `backend/volta_xess_backend.dll` (a copy of `libxess.dll`) |
| NVIDIA D3D12 NGX runtime | `NGX/volta_ngx.dll` | `backend/OptiScaler.dll` (keep the original name) or a compatible `backend/volta_ngx_backend.dll` |
| FSR 2.2.1 (`ffxFsr2ContextDispatch`) | `FSR2/volta_fsr2.dll` | `backend/volta_fsr2_backend.dll` (standalone D3D12 effect library for this version) |
| FSR 3.0.3 (`ffxFsr3UpscalerContextDispatch`) | `FSR3/volta_fsr3.dll` | `backend/volta_fsr3_backend.dll` (standalone D3D12 upscaling effect library for this version) |

> The game's “FSR 2” or “FSR 3” menu label alone cannot identify the API. Use **NativeFFX** if the game loads `amd_fidelityfx_upscaler_dx12.dll` or `amd_fidelityfx_dx12.dll`. The `FSR2` and `FSR3` adapters require the exact structure layouts of the versions listed above. Mixing versions will cause crashes. None of these adapters include frame generation or a full engine plug-in.

### Installation and verification

1. Follow the [ReShade add-on guide](ReShade.en.md) to install ReShade, `volta-dlss5.addon64`, and the model pack. Verify that NR works in Present mode.
2. Exit the host. Extract the chosen adapter to a separate writable directory and add the backend copy. For XeSS, use the following layout.
   ```text
   VoltaAdapters/
     XeSS/
       volta_xess.dll
       backend/
         volta_xess_backend.dll
   ```
3. Record the host's original library path, then point the host to the adapter's absolute path. Restart the host and enable the corresponding upscaler in the graphics settings. Placing the adapter in the ReShade directory alone will not route upscaling calls through it.
4. Press `Home` to open **Volta DLSS 5**. Set **Game input**, **NR position**, and **Model history** to **Auto**. During gameplay, check the detected game input, upscaling backend, input and output resolutions, and depth and motion status.

### Scene reprojection and motion trails

**Before upscale** processes the low-resolution render input. **After upscale** processes the upscaled scene. In both modes, NR computes the enhancement delta at Present. On the next frame, motion vectors reproject that delta onto the current image. Only the delta lags by one frame. The base image is always current.

Reprojection checks depth at the center and four interpolation samples to reject deltas from surfaces at different depths. It also compares the original colors of consecutive frames after correcting for pre-exposure. The enhancement fades near edges where motion changes abruptly. Pixels with unreliable matches keep their original color.

If you see trails around characters or fast-moving objects, leave **Game input** on **Auto**, set **NR position** to **Present before effects**, set **Network runs** to **Every frame**, and set **Model history** to **Auto**. This keeps motion vectors available and applies NR in the same frame. NR will also process any HUD the game has already drawn.

---

## D3D12 requirements and troubleshooting

### Resources, queues, and shaders

- **Queues and views** — Scene processing supports D3D12 with one main view per frame. Submit the upscaling command list to the same D3D12 direct queue used for presentation. Use Present mode for D3D11, separate asynchronous compute queues, multiple views, or statically linked upscalers.
- **Scene color formats** — Use single-sample 2D textures. Supported formats include SDR (`RGBA8`, `BGRA8`, and `RGB10A2` UNORM) and linear HDR (`RGBA16F` and `R11G11B10F`). For pre-upscale processing, valid input must cover the entire color texture.
- **Motion vectors and depth** — Motion vectors support `RG16F` and `RG32F`. Depth must be single-sampled and readable by the compute shader. Supported formats are `R32_FLOAT`, `R32_TYPELESS`, `D32_FLOAT_S8X24_UINT`, and `R32G8X24_TYPELESS`. The add-on automatically extracts the depth plane for the last two. The recommended input state is `NON_PIXEL_SHADER_RESOURCE` and the recommended output state is `UNORDERED_ACCESS`. When XeSS omits near and far clipping planes, the adapter approximates depth using an infinite far plane. It skips depth checks if the depth origin has an offset. The NGX adapter does not infer the depth resource state.
- **NGX input states** — Use `volta_ngx.dll` only if you know the host's resource states. It assumes `NON_PIXEL_SHADER_RESOURCE` (`64`) for color and motion inputs and UAV for output by default. To override the input state, create `volta_ngx.ini` alongside the adapter and set `[DX12] InputState` to `64` (non-pixel shader read), `128` (pixel shader read), or `192` (combined read).
- **Command list state** — Scene compositing binds a compute pipeline, root signature, and root parameters on the current command list while keeping the descriptor heaps in place. The host and upscaling library must rebind their own state before subsequent draws or dispatches.

### Troubleshooting

- **The panel detects the upscaling API but still shows Present.** The add-on checks the submission queue and frame correspondence across consecutive frames. If multiple presentations occur between upscaling calls or the upscaling commands miss the presentation queue deadline, the add-on discards that frame's upscaling resources. **Auto** falls back to Present. If you lock the position to an unavailable stage, NR pauses.
- **The panel detects motion vectors but reports zero motion.** Disable in-game frame generation and try again. Generated frames lack a matching upscaling dispatch, so the add-on discards motion textures that it cannot match safely. Upscaling may pause while loading a save or displaying a loading screen. The add-on rebuilds history when gameplay resumes.
- **The panel reports an unsupported `R11G11B10F` scene.** Check that you generated `vdlss_small.pack` with the current repository's `vdlss/export.py` or template tool. The pack must contain the shared `R11G11B10F` kernels. Otherwise, **Auto** falls back to Present.
- **NR has no visible effect or the upscaler fails to start.** Look for `NR scene active` or `NR paused` in `ReShade.log` and check which DLL paths the host actually loaded. If the upscaler fails to start, verify the `backend/` filenames, x64 architecture, versions, and dependencies.
- **Undo a manual installation.** Restore the original library path and upscaling settings in the host. Exit the host, then remove the standalone adapter directory you extracted.

---

## API references and test coverage

- **API references** — [AMD FidelityFX API](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/upscalers/include/ffx_upscale.h), [Intel XeSS D3D12](https://github.com/intel/xess/blob/de0fb9c1c510661c571164e1418ceca8101dab69/inc/xess/xess_d3d12.h#L22-L68), [NVIDIA NGX](https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/include/nvsdk_ngx.h), [AMD FSR 2.2.1](https://github.com/GPUOpen-Effects/FidelityFX-FSR2/blob/v2.2.1/src/ffx-fsr2-api/ffx_fsr2.h#L103-L149), and the [OptiScaler FSR 3.0.3 descriptor](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler/include/fsr3/ffx_fsr3upscaler.h#L175-L232).
- **Automated tests** — D3D12 end-to-end regression tests passed on a Tesla V100 with the actual AMD FidelityFX DX12 `1.0.1.39157` (FSR 3.1.3 / 2.3.2) and Intel XeSS `2.0.2.68` libraries. Coverage included verification of all 72 exports, 2× upscaling, occlusion checks with a flat depth plane and a reversed-Z depth discontinuity, HUD isolation, and simulated nested NGX calls. The `FSR2` and `FSR3` adapters passed ABI and pipeline regression tests with mock backends.
- **In-game tests** — Testing in *The Last of Us Part I* at 4K with frame generation disabled verified native FSR motion input, DLSS routed through OptiScaler `ce7aba6e` to XeSS 2.0.2, scene writeback before and after upscaling with `R11G11B10F` color and `D32_FLOAT_S8X24_UINT` depth, and native 4K 1:1 passthrough.
