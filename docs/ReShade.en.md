# Volta DLSS 5 ReShade add-on guide

[简体中文](ReShade.md) | **English**

`volta-dlss5.addon64` is a 64-bit ReShade add-on for **NVIDIA Volta GPUs (Tesla V100 and Titan V)**. It supports **D3D11 and D3D12** games with **SDR, HDR10, or scRGB** output. The panel, available in English and Simplified Chinese, lets you adjust the look of Neural Rendering (NR), run multiple passes, choose where NR runs among ReShade effects, and integrate NR with D3D12 upscalers. Use it only in single-player games that allow add-ons and mods.

---

## Contents

- [Installation](#installation)
  - [Installing with Volta Setup](#installing-with-volta-setup)
  - [Check and repair](#check-and-repair)
  - [Installing from the source tree](#installing-from-the-source-tree)
  - [External ReShade injection](#external-reshade-injection)
  - [Manual installation](#manual-installation)
- [In-game checks and hotkeys](#in-game-checks-and-hotkeys)
- [Appearance and fine-tuning](#appearance-and-fine-tuning)
- [Choosing the game input and NR position](#choosing-the-game-input-and-nr-position)
- [ReShade.ini reference](#reshadeini-reference)
- [Troubleshooting and removal](#troubleshooting-and-removal)

---

## Installation

### Installing with Volta Setup

Close the game, extract the entire release archive into a separate folder, and run `Volta-Setup.exe`. Use the language selector in the upper-right corner to switch between Simplified Chinese and English.

- **Standard package (`Volta-DLSS5-ReShade.zip`)** — Setup looks for an existing `vdlss_small.pack`. You can also click **Browse…** to select your own [Small model pack or logical weights](ModelTool.en.md). Setup converts and verifies the model locally on the CPU. It downloads and verifies ReShade 6.8.0 with full add-on support and OptiScaler as needed, caching them in `%LOCALAPPDATA%\Volta-DLSS5\runtime-cache`.
- **Offline one-click package (`Volta-DLSS5-ReShade-OneClick.zip`)** — This archive includes the Small model, ReShade, and the required runtime files. Keep `Volta-Data` next to `Volta-Setup.exe`. You can install offline without selecting a separate model.

1. Click **Browse…** and select the game executable that renders the frames. Skip the launcher. Leave **Integration** set to **Automatic** and review the **Installation plan**.
   - If Setup finds `nvngx_dlss.dll` or `sl.dlss.dll`, it prioritizes **DLSS → XeSS** through OptiScaler and keeps the game's original DLSS DLL.
   - Setup also lists native FSR and XeSS libraries that meet the API and version requirements. It skips incompatible libraries and leaves them intact.
   - To process only the final frame at Present and skip upscaler integration, select **Present only**.
2. Click **Install** or, for an existing installation, **Update**.
   - Whenever Setup needs to replace or restore an original game upscaler library or use the alternate loader filename (`winmm.dll`), it lists the affected files, operations, and backup directory in a confirmation dialog.
   - The default is **No, cancel**. Review the changes and select **Allow these changes** to let Setup write to the game directory.
3. Start the game and open its graphics settings. Choose an upscaler listed in the installation plan. For OptiScaler, choose **DLSS**. Setup leaves the game's graphics settings unchanged. Press `Home` in the game and open the **Volta DLSS 5** tab to check the status.

> Setup scans the game directory and common Unreal Engine `Plugins` directories. If the game loads DLSS from another location, select **DLSS via OptiScaler** manually. See the [D3D12 upscaling adapter guide](UpscaleAdapters.en.md) for API details and version requirements.

### Check and repair

Close the game, open `Volta-Setup.exe`, select the same game executable you used for installation, and click **Check & Repair**.

1. Setup starts with a **read-only check** of the installation record, managed file hashes, upscaler configuration, and original backups. It lists missing files and conflicts. A clean report confirms file integrity. Check the active upscaler in the game.
2. If Setup finds issues, review the report and click **Repair**. Setup uses the previous installation plan to restore missing managed files and fix supported upscaler settings. Repair requires a usable Small model. Checking and uninstalling work without a model. To add an upscaler introduced by a game update, click **Back to plan**, then **Update**.
3. Setup stops to protect your files if a game update has overwritten an original library or managed adapter, or if an original backup is corrupt. Keep the report and backups and check the game version first. Never overwrite updated game files with an old backup.

### Installing from the source tree

Follow the [build instructions](../README.en.md#building-packaging-and-testing) to prepare `tools/reshade-sdk/bin/ReShade64.dll`, build the native targets, and generate the model pack. The default `--pack` path is `build/packs/vdlss_small.pack`. To route DLSS through OptiScaler, also prepare the matching OptiScaler version. The default `--optiscaler` directory is `build/optiscaler-pinned`.

Close the game. From the repository root, preview the installation with `--dry-run` before running the install command.

```powershell
$game = "D:\Games\Example\Game.exe"
.\tools\venv\Scripts\python.exe tools/install_reshade.py $game --dry-run
.\tools\venv\Scripts\python.exe tools/install_reshade.py $game
```

If the preview prints `--approve <hash>`, the planned changes affect original upscaler libraries or use `winmm.dll`. Review the list, then append **the full `--approve …` value from that preview** to the install command. If the target files or operations change, run the preview again for a new approval value.

| Command-line option | Effect |
| :--- | :--- |
| `--mode auto` (default) | Prioritizes DLSS via OptiScaler when detected and also integrates compatible native FSR and XeSS libraries. Falls back to Present only if none are detected. |
| `--mode present` | Installs only ReShade, the add-on, the marker effect, and the model pack. Switching back to this mode restores the original libraries for adapters managed by Setup. |
| `--mode dlss` | Explicitly configures DLSS via OptiScaler and also checks for native FSR and XeSS. |
| `--check` | Checks the installation and backups without making changes. |
| `--repair` | Restores missing or misconfigured managed files using the original plan. Preview with `--dry-run` first. |
| `--uninstall` | Restores backups and removes all files managed by Setup. Preview with `--dry-run` first. |

`Volta-Setup.exe` also supports these options for command-line use. Add `--install` explicitly when installing and use `--model <path>` to select weights or a model pack. Setup writes the log and approval values to `%LOCALAPPDATA%\Volta-DLSS5\setup.log`.

When routing DLSS through OptiScaler, Setup normally installs OptiScaler as `dxgi.dll`, which in turn loads `ReShade64.dll` from the same directory. If another `dxgi.dll` already exists and `winmm.dll` is available, Setup asks for confirmation to use `winmm.dll` for OptiScaler and keep the existing `dxgi.dll`. Without DLSS routing, ReShade provides `dxgi.dll`. Setup stops if it encounters an incompatible loader and leaves it intact.

### External ReShade injection

For D3D12 games, you can keep all files outside the game directory. Place ReShade and the add-on in a separate folder and use `dlss5.exe --reshade` to inject ReShade when the game process starts.

1. Prepare the following files in the separate folder.
   - Rename `ReShade64.dll` from ReShade 6.8.0 or later with full add-on support to `ReShade64.asi`. This prevents ReShade from falling back to the game directory for its configuration.
   - Add `volta-dlss5.addon64`, `vdlss_small.pack`, and `reshade-shaders\Shaders\VoltaDLSS5.fx`.
   - Add a `ReShade.ini` that points to this folder. Set `AddonPath=.` under `[ADDON]` and use relative search paths.
2. Run the injector and let it wait for the game to start.

```powershell
.\build\native\dlss5.exe --elevate --target YourGame.exe --reshade "D:\Volta-Data\ReShade64.asi" --timeout 300
```

> The repository also includes [`tools/package_inject_packs.py`](../tools/package_inject_packs.py) to build standalone external injection packages for *Silver Palace* and *Neverness to Everness*. Each package includes a graphical launcher and built-in verification.

### Manual installation

1. Install [ReShade](https://reshade.me/) 6.8.0 or later **with full add-on support** for the target game.
2. Copy `volta-dlss5.addon64` into the ReShade add-on directory, usually next to the ReShade DLL the game loads.
3. Place `vdlss_small.pack` next to the add-on or in the shared folder `%LOCALAPPDATA%\Volta-DLSS5\`. You can also specify a location with `PackPath` in `ReShade.ini`.
4. To run NR between effects, put `reshade-shaders\Shaders\VoltaDLSS5.fx` in a directory on ReShade's shader search path.

> Copying the `.addon64` file alone does not install OptiScaler or native upscaling adapters. For manual integration, see the [D3D12 upscaling adapter guide](UpscaleAdapters.en.md).

---

## In-game checks and hotkeys

### In-game checks

1. Verify that the game runs on the Volta GPU. For a compute card without display outputs, set the game executable to **High performance** in Windows graphics settings.
2. Press `Home` to open ReShade and select the **Volta DLSS 5** tab. If the panel floats in its own window, drag it to the top tab bar to dock it.
3. Check the graphics API (`D3D11` or `D3D12`), output resolution, pixel format, color space (`SDR`, `HDR10`, or `scRGB`), and inference time in the status bar.
4. If you installed an upscaling adapter, check **Detected input** (or **OptiScaler input**) and **Backend**. With OptiScaler, you will typically see `DLSS` → `XeSS`. The backend may also show `FSR` or `Native 1:1`. For native FSR or XeSS, the input and backend match.
5. **Game input** and **NR position** both default to **Auto**. In compatible D3D12 games, NR switches to **After upscale** once the scene textures, motion vectors, and depth remain stable across frames. If depth is unavailable at startup, NR stays at **Present before effects**.
6. Start with **NR resolution** set to `1280×720` and **Network runs** set to **Every frame**. Press `Ctrl+Alt+F11` for a split-screen comparison with the original on the left and DLSS 5 on the right.
7. If HDR output looks too bright or too dark, set **Fine-tune → HDR white** to match the game's **Paper White** setting.

> D3D11 uses shared D3D12 textures and fences on the same GPU to feed the inference pipeline. It requires driver support for `ID3D11Device5` and `ID3D11DeviceContext4` and a single-sample back buffer.

### Add-on hotkeys

These hotkeys work while the game window is in the foreground, even when the ReShade overlay is open.

| Hotkey | Action |
| :--- | :--- |
| `Ctrl+Alt+F10` | Toggle DLSS 5. |
| `Ctrl+Alt+F11` | Toggle split-screen comparison (original on the left, DLSS 5 on the right). |
| `Ctrl+Alt+F7` | Toggle the performance overlay in the upper-left corner. It appears after the effects run. |
| `Ctrl+Alt+F6` | Export a diagnostic frame to `volta-dlss5-dump\frameNNN`. Use `DumpDir` to change the directory. |

---

## Appearance and fine-tuning

The panel follows the ReShade interface language by default. If ReShade has no language set, the panel uses the Windows display language. To override this, set `Language=zh-CN` or `Language=en` under `[VOLTA-DLSS5]` in `ReShade.ini`. Leave the value blank to restore automatic detection.

| Panel control | Configuration key | Range and effect |
| :--- | :--- | :--- |
| NR strength | `Intensity` | `0.00–1.00` (default `1.00`). Controls how much of the final result blends into the original frame after all passes. |
| NR style | `Style` | `0` Standard, `1` Natural, `2` Cinematic. |
| NR local tone | `Tone` | `0.00–1.00` (default `1.00`). Adjusts local lighting and contrast. |
| NR structure | `Structure` | `0.00–1.00` (default `1.00`). Adjusts how much the model changes geometric detail and texture structure. |
| NR Skin | `Skin` | Integer `0–100` (default `100`). Lower values reduce changes to faces. Overall lighting and tone can still affect faces at `0`. |
| NR Passes | `Passes` | Integer `1–4` (default `1`). Runs inference 1–4 times on the same frame. Each additional pass takes the previous pass's output as input and adds GPU time. |
| Multi-Pass Delta | `DeltaPasses` | `0.00–3.00` (default `0`, off). Reapplies the changes from the last pass in sRGB space **without running inference again**. Also works with one pass. |
| Fine-tune → Edit Strength | `EditStrength` | `0.00–2.00` (default `1.00`). Scales the brightness and color changes after each pass before feeding the next pass. All passes share this setting. |
| Fine-tune → HDR white | `HdrWhite` | `80–500` nits or Auto (`0`). Auto uses `203` nits, or `80` nits for scRGB when HDR is off on the display. |

### Per-pass settings

Set **NR Passes** to `2` or higher. Expand the section for any of passes 2–4 and clear **Same as Pass 1** to adjust its style, local tone, structure, and skin settings independently. Re-enabling **Same as Pass 1** preserves your custom values.

In `ReShade.ini`, set `Pass2FollowPass1=0` and specify `Pass2Style`, `Pass2Tone`, `Pass2Structure`, and `Pass2Skin`. Use the corresponding `Pass3*` and `Pass4*` keys for passes 3 and 4.

### How Edit Strength and Multi-Pass Delta work

**Edit Strength** (`EditStrength`) scales the change in exposure stops for each color channel in linear light. For example, increasing a channel from `0.1` to `0.2` adds one stop. At `2.0`, the same edit adds two stops, bringing the channel to `0.4`. Near black, the adjustment gradually becomes linear to avoid amplifying noise in shadows.

**Multi-Pass Delta** (`DeltaPasses`) takes the last pass's input $A$ and output $B$ in sRGB space. For a multiplier $k$, it computes $\operatorname{clamp}(B + k \cdot (B - A),\ 0,\ 1)$ and then blends the result with the original using **NR strength**. Lower the multiplier if edges or highlights look too strong.

---

## Choosing the game input and NR position

### Reading the status bar

**Detected input** shows the game's upscaler calls observed in the last second. Below it, the panel shows the active NR path and the resolutions before and after upscaling. Frame generation, asynchronous compute queues, or incompatible textures can prevent the add-on from consistently matching upscaler data to frames. Leave both **Game input** and **NR position** on **Auto** to let NR fall back to Present while the game continues upscaling. The performance overlay in the upper-left corner updates the smoothed inference time every 0.5 seconds.

### Game input (`Route`) and DLSS output

- **Auto** (default) follows the active DLSS, FSR, or XeSS integration. NR runs at Present when upscaler data is unavailable.
- **DLSS**, **FSR**, and **XeSS** lock NR to the selected input. If the game uses a different API, the add-on pauses NR and displays a message.
- **Universal Present** ignores all upscaling adapters and processes the final frame at Present.
- **DLSS output** appears when Setup or a [dedicated OptiScaler configuration](UpscaleAdapters.en.md#choosing-the-dlss-output) routes DLSS through OptiScaler. Choose **Off** (native 1:1 passthrough), **FSR**, or **XeSS**, then restart the game. **Off** requests native resolution without temporal anti-aliasing and retains motion vectors and NR. If the game still renders below the target resolution or uses an incompatible texture format, XeSS handles upscaling automatically and the panel displays a message.

### NR position (`Position`)

| Processing order | NR position | Requirements |
| :--- | :--- | :--- |
| Low-resolution scene → NR → upscaler → effects | **Before upscale** | D3D12 with a compatible adapter, color texture, and motion vector texture |
| Upscaler → NR → further game rendering (HUD) → effects | **After upscale** | D3D12 with a compatible adapter, output texture, and motion vector texture |
| Final frame → NR → effects | **Present before effects** | D3D11 or D3D12 |
| Final frame → effects → NR | **Present after effects** | D3D11 or D3D12 |
| Some effects → NR → remaining effects | **Present at marker** | D3D11 or D3D12 with `VoltaDLSS5.fx` enabled |
| Automatic selection (default) | **Auto** | Switches to **After upscale** once scene data, motion vectors, and depth are stable. Otherwise uses **Present before effects**. |

To place NR between effects, copy `reshade-shaders\Shaders\VoltaDLSS5.fx` to the ReShade shader directory. Enable `VoltaDLSS5` on ReShade's **Home** tab or click **Switch on VoltaDLSS5** in the add-on panel. Drag the marker to the desired position in the effect list. Effects above the marker run before DLSS 5. Effects below it run on the DLSS 5 result. The marker itself draws no pixels. If effects are disabled or `VoltaDLSS5` is off, NR runs before effects and the panel explains why.

### Latency, HUD rendering, and automatic fallback

- **Before upscale** and **After upscale** run the selected number of passes every frame without Present reuse. NR reprojects the previous frame's changes (the NR delta) onto the current scene using current motion vectors. The base image stays current. Only the NR delta lags by one frame. HUD elements drawn after upscaling stay out of scene inference.
- **Present** (before effects, after effects, or at the marker) processes the final frame, including the game UI. Inference runs on the same frame by default. Choose `1/2` or `1/3` to reuse the delta between runs for higher frame rates. Present can also use motion vectors from an integrated upscaler. For same-frame processing with motion vectors, set **Game input** to **Auto**, **NR position** to **Present before effects**, **Network runs** to **Every frame**, and **Model history** to **Auto**.
- **Depth loss and history resets** affect automatic positioning. The initial switch to **After upscale** requires consecutive frames with valid scene data, motion vectors, and depth. If only depth drops out briefly, NR stays after upscaling and uses motion vectors and comparisons of the original colors for alignment. Depth-based occlusion checks resume after two consecutive frames with valid depth. If the scene or motion vectors become invalid, or if the game repeatedly requests a history reset, NR transitions back to **Present before effects**. If you manually lock the position to **Before upscale** or **After upscale**, NR pauses when the requirements are unmet.

---

## ReShade.ini reference

The add-on stores these settings in the `[VOLTA-DLSS5]` section of `ReShade.ini`.

| Key | Type or values | Description |
| :--- | :--- | :--- |
| `Enabled` | `0` / `1` | Master switch (default `1`). |
| `View` | `0` / `1` / `2` | `0` NR, `1` Original, `2` Split. |
| `Intensity` / `Tone` / `Structure` | `0.0..1.0` | Overall blend strength, local tone, and structure (default `1.0`). |
| `Style` | `0` / `1` / `2` | `0` Standard, `1` Natural, `2` Cinematic. |
| `Skin` | `0..100` | NR Skin strength (default `100`). |
| `Passes` | `1..4` | Consecutive inference passes per frame (default `1`). |
| `Pass2FollowPass1` | `0` / `1` | Pass 2 follows pass 1 by default (`1`). At `0`, it uses `Pass2Style`, `Pass2Tone`, `Pass2Structure`, and `Pass2Skin`. Use `Pass3*` and `Pass4*` for passes 3 and 4. |
| `EditStrength` | `0.0..2.0` | Scales the edits after each pass (default `1.0`). |
| `DeltaPasses` | `0.0..3.0` | Multiplier for the additional delta from the final pass (default `0.0`, off). |
| `Width` / `Height` | Integers | Fix the inference resolution to one supported by the pack. Set both to `0` for automatic selection up to `MaxHeight` (default `1080`). |
| `Reuse` | `0` / `1` / `2` | Frames that reuse the delta after each inference at Present (`0` = every frame, `1` = 1/2, `2` = 1/3). NR always runs every frame before or after upscaling. |
| `Temporal` | `0` / `1` / `2` | Model history. `0` Off, `1` Zero motion, `2` Auto (default, uses compatible D3D12 motion vectors when available). |
| `Route` | `0..4` | `0` Auto (default), `1` DLSS, `2` FSR, `3` XeSS, `4` Universal Present. |
| `Position` | `0..5` | `0` Present before effects, `1` Present after effects, `2` Present at marker, `3` Before upscale, `4` After upscale, `5` Auto (default). `Route=4` supports only `0..2`. |
| `OptiScalerDlssOnly` | `0` / `1` | Treats internal backend calls as DLSS input in a dedicated DLSS-only OptiScaler configuration (`1` for DLSS via OptiScaler, `0` for a standalone installation). |
| `ManageDlssOutput` | `0` / `1` | Lets the panel read and write the upscaler output and render scale in the dedicated OptiScaler configuration (`1` for DLSS via OptiScaler). |
| `HdrWhite` | `0` or `80..500` | HDR reference white in nits. `0` selects Auto (`203` nits, or `80` for scRGB on a non-HDR display). |
| `ShowStats` | `0` / `1` | Toggles the performance overlay in the upper-left corner. |
| `PackPath` / `DumpDir` | Path strings | Model pack path and diagnostic frame directory. Relative paths start at the add-on directory. |
| `Language` | `zh-CN` / `en` / blank | Panel language. Leave blank to follow the ReShade or Windows display language. |

---

## Troubleshooting and removal

- **Missing model pack.** Check for `vdlss_small.pack` next to the add-on or in `%LOCALAPPDATA%\Volta-DLSS5\`, or check `PackPath` in `ReShade.ini`. The add-on loads the pack automatically once it becomes available, without a game restart.
- **Standing by** means `dlss5.exe` (`voltanr_hook.dll`) already handles this D3D12 game. To switch to the ReShade add-on, close `dlss5.exe` and restart the game.
- **Diagnostics.** Search `ReShade.log` for `Volta DLSS 5`, `NR scene active`, or `D3D12 motion vectors active`. Press `Ctrl+Alt+F6` to export a diagnostic frame locally.
- **Removal after using Setup or the script.** Close the game, select the same game executable in `Volta-Setup.exe`, click **Uninstall**, and confirm. Alternatively, run `install_reshade.py <Game.exe> --uninstall`. Setup uses the installation record to restore the original files from backup and remove all managed files. It stores backups and installation records in `%LOCALAPPDATA%\Volta-DLSS5\reshade-backups`.
- **Removal after manual installation or external injection.** For a manual installation, restore the original host library paths and OptiScaler settings. Close the game and delete only the files you added to preserve your existing ReShade presets. External injection leaves the game directory untouched, so you can simply delete the separate folder you extracted.
