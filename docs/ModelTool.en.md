# Build the Small model pack locally

[简体中文](ModelTool.md) | **English**

Neither this repository nor the standard release includes proprietary model weights. On Windows x64, the CPU-only command-line tool `model_tool.exe` uses your weights and the weight-free template `vdlss_small.vdt` to build `vdlss_small.pack` and verify its SHA-256 hash. **You can build the pack without Python, the CUDA Toolkit, or a running game.**

---

## Using the installer

- **Standard package (`Volta-DLSS5-ReShade.zip`)** — `Volta-Setup.exe` automatically looks for an existing `vdlss_small.pack`. You can also click **Browse…** next to **Small model pack or your own weights** to select a `.safetensors` file or a compatible `.pack`. The installer converts the model and verifies its hash locally.
- **Offline one-click package (`Volta-DLSS5-ReShade-OneClick.zip`)** — This package includes `Volta-Data\vdlss_small.pack`. Extract the entire archive, keep `Volta-Data` next to `Volta-Setup.exe`, and follow the [installation guide](ReShade.en.md#installing-with-volta-setup). If verification fails, extract the entire archive again.

You can switch between DLSS, FSR, and XeSS in the game without rebuilding the pack. You can also run the scan under [Check & Repair](ReShade.en.md#check-and-repair) or uninstall without selecting a model. To perform a repair, you need a valid source file for the Small model.

---

## Manual conversion

### What you need

On Windows x64, keep `model_tool.exe` and `vdlss_small.vdt` in the same folder. The standard package includes both files in `model-tool/`. All processing runs locally on the CPU.

Use one of the following inputs. Make sure you have permission to use the weights.

- **Logical weights for the 31-block Small model** — Use `dlssnr-small-weights-logical.safetensors` or `NeuralRendering-Small.dlssmodel\weights.safetensors` with the same tensor layout.
- **Compatible Volta Small `.pack`** — The weight layout must match the template. The tool extracts the weights and repacks them with the current template's execution plan and `sm_70` kernels.

> The tool does not support `nvngx_dlssnr.dll`, the original `packed.safetensors`, or other model variants. The `vdlss_small.vdt` template contains only the project's compiled `sm_70` kernels, an execution plan without weights, tensor reordering instructions, and checksums. The template alone cannot produce a model.

### Run the conversion

Drag the source file onto `model-tool\model_tool.exe`. By default, the tool writes `vdlss_small.pack` next to the executable. Alternatively, open PowerShell in the `model-tool` folder and run one of these commands.

```powershell
# Build from logical weights
.\model_tool.exe "D:\Models\dlssnr-small-weights-logical.safetensors"

# Specify an output filename. The tool will not overwrite an existing file.
.\model_tool.exe "D:\Models\input.pack" ".\vdlss_small.pack"
```

### Verify the pack and make it available to ReShade

Before writing to disk, `model_tool.exe` uses SHA-256 to verify that the output matches the template's reference pack byte for byte. If verification fails, the tool writes nothing. If the output file already exists, choose a different filename.

Use any of these options so the ReShade add-on can find the pack.

1. Place `vdlss_small.pack` next to `volta-dlss5.addon64`.
2. Share the pack across games by saving it at `%LOCALAPPDATA%\Volta-DLSS5\vdlss_small.pack`.
3. Set `PackPath` under `[VOLTA-DLSS5]` in `ReShade.ini` to a custom path.

### Safety and distribution

The template contains compiled code that runs on the GPU. Obtain it from a trusted source or build it yourself. SHA-256 verification detects corruption or version mismatches. It does not authenticate the publisher. Do not distribute the generated model pack, original weights, or proprietary third-party DLLs with a release.

---

## Building and testing the template for development

To generate `vdlss_small.vdt`, you need a local reference pack at `build/packs/vdlss_small.pack`, the matching logical weights, and the `build/ptx/*.cubin` files created when you exported that pack. The template generation and test scripts use only the Python 3.11+ standard library. Neither a GPU nor PyTorch is required.

```powershell
# 1. Build model_tool.exe
.\tools\venv\Scripts\python.exe .\tools\build_native.py model_tool

# 2. Generate the weight-free template -> build/native/vdlss_small.vdt
.\tools\venv\Scripts\python.exe .\tools\model_template.py

# 3. Run the template and conversion regression tests
.\tools\venv\Scripts\python.exe .\tools\test_model_tool.py
```

- After changing `kernels/shared.cu` or other runtime kernels, export the reference pack again. For changes limited to `shared.cu`, you can use `--refresh-shared`. Then regenerate `vdlss_small.vdt` and run the tests.
- To test repacking an existing `.pack`, pass `--old "D:\Models\source.pack"` to the test script.
