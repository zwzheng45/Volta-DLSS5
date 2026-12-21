# 在本机生成 Small 模型包

**简体中文** | [English](ModelTool.en.md)

本仓库与标准发行包不包含专有模型权重。通过纯 CPU 命令行工具 `model_tool.exe` 与无权重模板 `vdlss_small.vdt`，你可以在本机 Windows x64 环境下直接将自备权重构建为经过 SHA-256 校验的 `vdlss_small.pack`，**无需安装 Python、CUDA Toolkit 或启动游戏**。

---

## 通过安装器自动处理

- **标准包（`Volta-DLSS5-ReShade.zip`）**：`Volta-Setup.exe` 会自动查找已有的 `vdlss_small.pack`，也可在「Small 模型包或自有权重 / Small model pack or your own weights」旁点击「浏览 / Browse」选择自备的 `.safetensors` 或兼容 `.pack`，安装器会在本机自动完成转换与哈希校验。
- **离线一键包（`Volta-DLSS5-ReShade-OneClick.zip`）**：已内置 `Volta-Data\vdlss_small.pack`。请完整解压并保持 `Volta-Data` 与 `Volta-Setup.exe` 同级，直接按[安装器指南](ReShade.md#用安装器部署)部署即可。若提示校验失败，请重新完整解压该一键包。
- 在游戏中切换 DLSS、FSR 或 XeSS 均不需要重新生成模型包。使用[检查与修复](ReShade.md#检查与修复)或卸载时无需选择模型；执行修复需要可用的 Small 模型源文件。

---

## 手动转换

### 准备工作

仅需 Windows x64、`model_tool.exe` 与同目录的 `vdlss_small.vdt`（位于标准包的 `model-tool/` 目录），所有计算均在本地 CPU 完成。

准备以下任一自备且有权使用的源文件：

- **Small 31-block 逻辑权重**：`dlssnr-small-weights-logical.safetensors`，或张量布局一致的 `NeuralRendering-Small.dlssmodel\weights.safetensors`。
- **兼容的 Volta Small `.pack`**：使用与模板一致的权重布局；工具会提取其中的权重并按当前模板的执行计划与 `sm_70` 内核重新打包。

> 不支持 `nvngx_dlssnr.dll`、原始 `packed.safetensors` 或其他规格模型。`vdlss_small.vdt` 仅包含项目编译的 `sm_70` 内核、无权重执行计划、张量重排指令与校验值，单独使用无法生成模型。

### 执行转换

将源文件直接拖放到 `model-tool\model_tool.exe` 上，默认在同目录生成 `vdlss_small.pack`；也可在 `model-tool` 目录打开 PowerShell 执行：

```powershell
# 从逻辑权重生成
.\model_tool.exe "D:\Models\dlssnr-small-weights-logical.safetensors"

# 指定输出文件名（不会覆盖已存在的同名文件）
.\model_tool.exe "D:\Models\input.pack" ".\vdlss_small.pack"
```

### 校验与放置位置

- `model_tool.exe` 在写盘前会校验输出文件的 SHA-256，仅在与模板对应的目标参考包逐字节一致时才会生成文件；目标文件已存在时会拒绝覆盖，请先更换输出文件名。
- 将生成的 `vdlss_small.pack` 放到以下任一位置即可被 ReShade 插件自动发现：
  1. `volta-dlss5.addon64` 同级目录；
  2. 共享目录 `%LOCALAPPDATA%\Volta-DLSS5\vdlss_small.pack`；
  3. 在 `ReShade.ini` 的 `[VOLTA-DLSS5]` 下通过 `PackPath` 指定自定义路径。

### 安全与分发提示

模板中包含供 GPU 执行的编译内核代码，请仅从可信来源或自行源码构建获取。SHA-256 校验用于发现文件损坏或版本不匹配，不代表对发布者身份的签名验证。请勿随发行包分发生成的模型包、原始权重或第三方专有 DLL。

---

## 开发者构建模板与测试

生成 `vdlss_small.vdt` 需要本地参考模型包 `build/packs/vdlss_small.pack`、对应的逻辑权重文件，以及导出该参考包时生成的 `build/ptx/*.cubin`。模板生成与测试脚本仅依赖 Python 3.11+ 标准库，不需要 GPU 或 PyTorch。

```powershell
# 1. 编译 model_tool.exe
.\tools\venv\Scripts\python.exe .\tools\build_native.py model_tool

# 2. 生成无权重模板 -> build/native/vdlss_small.vdt
.\tools\venv\Scripts\python.exe .\tools\model_template.py

# 3. 运行模板与转换回归测试
.\tools\venv\Scripts\python.exe .\tools\test_model_tool.py
```

- 修改 `kernels/shared.cu` 或其他运行时内核后，须先重新导出（或 `--refresh-shared` 刷新）参考模型包，再重新生成 `vdlss_small.vdt` 并运行测试。
- 如需同时验证从已有 `.pack` 重新打包的路径，可给测试脚本传入 `--old "D:\Models\source.pack"`。
