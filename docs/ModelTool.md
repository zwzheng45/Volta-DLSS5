# 在本机生成 Small 模型包

玩家只需 Windows x64、可信发行包中的 `model_tool.exe` 和同目录的 `vdlss_small.vdt`，无需安装 Python、CUDA Toolkit 或运行游戏。所有处理都在本机 CPU 完成。

请准备自己有权使用的下列文件之一。

- Small 31-block 的逻辑权重 `dlssnr-small-weights-logical.safetensors`，或数据布局相同的 `NeuralRendering-Small.dlssmodel\weights.safetensors`。
- 已导出的 Volta Small `.pack`，需包含模板所用的权重布局。升级时，工具会保留本地权重，使用模板里的执行计划和 CUDA 内核。

不接受 `nvngx_dlssnr.dll`、原始 `packed.safetensors` 或其他模型。`vdlss_small.vdt` 只提供项目内核、去掉模型参数值的执行计划、转换指令和校验值，单独使用无法生成模型。

## 操作

把输入文件拖到 `model_tool.exe` 上，默认在工具目录生成 `vdlss_small.pack`。也可在 PowerShell 里执行以下任一命令，查看具体提示。

```powershell
.\model_tool.exe "D:\Models\dlssnr-small-weights-logical.safetensors"
.\model_tool.exe "D:\Models\old.pack" ".\updated.pack"
```

工具校验生成文件的 SHA-256，只有与模板所对应的参考包完全一致才会写盘。已有同名文件时请指定新文件名。将生成的包命名为 `vdlss_small.pack`，放到插件旁或用户的 `%LOCALAPPDATA%\Volta-DLSS5` 目录。也可在插件的 `PackPath` 中指定其他路径。保留原文件便于回退。

模板含将由 GPU 执行的代码，请从可信来源取得。校验值用于发现损坏和版本不匹配，不能验证发布者。请勿随发行包分发生成的模型、原始权重或第三方 DLL。

## 开发者构建

需要本地 Small 参考包、对应逻辑权重和导出该包的 `build/ptx/*.cubin`。模板生成和测试脚本使用 Python 3.11 或更高版本的标准库。更换 `shared.cubin` 后请先刷新参考包，重新生成模板并运行测试。

```powershell
.\tools\venv\Scripts\python.exe tools\build_native.py model_tool
.\tools\venv\Scripts\python.exe tools\model_template.py
.\tools\venv\Scripts\python.exe tools\test_model_tool.py
```

如有旧包，可给测试脚本传入 `--old "D:\Models\old.pack"`，覆盖跨版本转换。
