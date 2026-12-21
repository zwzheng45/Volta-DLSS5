# D3D12 超分适配器与 OptiScaler 集成指南

**简体中文** | [English](UpscaleAdapters.en.md)

Volta DLSS 5 的 D3D12 超分适配器可在游戏执行超分（DLSS / FSR / XeSS）时捕获场景色、运动矢量与深度纹理，使神经渲染支持**带运动与深度遮挡检测的时序历史**以及**超分前 / 超分后场景处理**。请仅在允许加载插件与模组的单机游戏中使用。

[图形化安装器](ReShade.md#用安装器部署)与源码部署脚本可自动同时接入 DLSS、原生 FSR 与原生 XeSS；进游戏后以游戏实际调用的接口为准。单独复制 `volta-dlss5.addon64` 不会自动安装适配器或 OptiScaler。

---

## 目录

- [自动检测与原版超分库处理](#自动检测与原版超分库处理)
- [在游戏中切换超分](#在游戏中切换超分)
- [OptiScaler 集成与 DLSS 输出切换](#optiscaler-集成与-dlss-输出切换)
  - [在面板选择 DLSS 接管后的处理方式](#在面板选择-dlss-接管后的处理方式)
  - [手动配合已有 OptiScaler](#手动配合已有-optiscaler)
- [手动部署独立适配器](#手动部署独立适配器)
- [D3D12 技术约束与排查](#d3d12-技术约束与排查)
- [接口依据与验证范围](#接口依据与验证范围)

---

## 自动检测与原版超分库处理

安装器的「自动检测 / Automatic」模式会扫描游戏主程序目录及子目录；若 EXE 位于 `Binaries\Win64`，还会同时扫描项目和引擎的 `Plugins` 目录（跳过备份、后端目录、OptiScaler 及 32 位目录）。

| 游戏内选项 | 检测目标 | 接入方式 |
| :--- | :--- | :--- |
| **DLSS** | `nvngx_dlss.dll` 或 `sl.dlss.dll` | 配置仅接收 DLSS 的 OptiScaler，默认由 XeSS 放大；**不改动游戏原生 DLSS 库** |
| **原生 FSR** | AMD D3D12 `amd_fidelityfx_dx12.dll`（`1.0` / `1.1`）或 `amd_fidelityfx_upscaler_dx12.dll`（`3.1` / `4.0` / `4.1`） | 经 `volta_native_ffx.dll` 转发至游戏自带的 AMD 运行库 |
| **原生 XeSS** | Intel `libxess.dll`（`2.0`） | 经 `volta_native_xess.dll`（完整匹配 72 个名称与序号导出）转发至游戏自带的 XeSS-SR 运行库 |

### 严格兼容性校验

安装器在不加载、不执行游戏代码的前提下读取目标 DLL 的 Windows PE 信息，逐项核对：
1. x64 架构与 DLL 属性；
2. 厂商（`CompanyName`）、产品名（`ProductName`）与文件主/次版本号；
3. **全部导出函数名称与序号**与对应适配器完全一致。

`amd_fidelityfx_loader_dx12.dll` 为加载器而非超分库，会被显式排除；静态链接的超分算法、帧生成库以及独立的 D3D11 XeSS 库不在自动接入范围内，所有未通过校验的 DLL 均原样保留。

### 备份与确认机制

每次需要接入、更新或还原游戏原版 FSR / XeSS 库时，安装器都会列出受影响的文件路径与备份目录并逐次征得确认（默认选项为取消）。同意后，安装器先将原件备份至 `%LOCALAPPDATA%\Volta-DLSS5\reshade-backups`，再把原版副本放入该 DLL 旁边的 `backend/volta_fsr_backend.dll` 或 `backend/volta_xess_backend.dll`，最后在原路径放入匹配的适配器。

若后端目录已有冲突文件、游戏更新改写了受管库或备份校验失败，安装器会主动中止；请先查看[检查与修复报告](ReShade.md#检查与修复)，不要手工覆盖冲突文件。

---

## 在游戏中切换超分

1. 在 ReShade 面板保持「接入方式 → 自动检测」、「NR 执行位置 → 自动」与「模型历史帧 → 自动」（`Route=0`、`Position=5`、`Temporal=2`）。
2. 在游戏画质菜单中选择预览中已接入的超分技术。游戏支持热切换时，插件会自动跟随新接口并重建历史；若游戏要求重启，按游戏提示操作即可。
3. 使用 OptiScaler 接管时，在游戏菜单中选择 **DLSS**；通过面板更改「DLSS 超分」输出后端后需重启游戏生效，该选项不会影响游戏原生 FSR 或 XeSS。
4. 游戏未启用 DLSS 时，已接入的原生 FSR / XeSS 仍可直接使用。若仅希望在 Present 阶段处理最终帧，可在安装器中选择「仅 Present / Present only」，或在面板中将接入方式切换为 `Universal Present`。

---

## OptiScaler 集成与 DLSS 输出切换

以下内容适用于支持[自定义提供程序的 OptiScaler 10 预览版](https://github.com/optiscaler/OptiScaler/blob/ce7aba6e9f4404689314e3dffe866806b3f44e5d/OptiScaler/misc/CustomProviders.h)（本仓库固定校验版本为 `v10.0.0-pre1_20261217_ce7aba6e`）。

### 在面板选择 DLSS 接管后的处理方式

通过 `Volta-Setup.exe` 或 `install_reshade.py` 部署 DLSS 接管后，可直接在 ReShade 面板中切换 **DLSS 超分** 输出，无需手动配置。手动配置步骤如下：

1. 将 `OptiScaler.ini` 放在 `volta-dlss5.addon64` 同级目录，在 `[Inputs]` 中设为仅接收 DLSS：
   ```ini
   [Inputs]
   EnableDlssInputs=true
   EnableXeSSInputs=false
   EnableFsr2Inputs=false
   EnableFsr3Inputs=false
   EnableFfxInputs=false
   ```
   同时确认 `[Libraries]` 未重定向游戏的其他超分库路径，以便原生 FSR / XeSS 可通过独立适配器工作。
2. 按下方目录结构部署 XeSS 与 FSR 提供程序（将标准包内 `optional/OptiScaler/XeSS/volta_xess_provider.dll` 复制并重命名为 `OptiScaler/libxess.dll`，将自备的 Intel 原版 `libxess.dll` 和 AMD 原版 `amd_fidelityfx_upscaler_dx12.dll` 分别放入对应 `backend/` 子目录）：
   ```text
   volta-dlss5.addon64
   OptiScaler.ini
   OptiScaler/
     libxess.dll                                    (来自 optional/OptiScaler/XeSS/volta_xess_provider.dll)
     backend/volta_xess_backend.dll                 (自备 Intel libxess.dll)
     custom/VoltaFSR/ffx/volta_fsr.dll              (来自 optional/OptiScaler/custom/VoltaFSR/ffx/)
     custom/VoltaFSR/ffx/backend/volta_fsr_backend.dll (自备 AMD amd_fidelityfx_upscaler_dx12.dll)
     volta_output.ini                               (安装器自动创建，手动部署时首次在面板切换后创建)
   ```
3. 在 `OptiScaler.ini` 的 `[Libraries]` 中将 `XeSSPath` 设为 `OptiScaler/libxess.dll` 的绝对路径，在 `[Upscalers]` 中设 `Dx12Upscaler=xess`，并关闭自定义画质倍率覆盖与输出二次缩放。
4. 在 `ReShade.ini` 的 `[VOLTA-DLSS5]` 中开启：
   ```ini
   OptiScalerDlssOnly=1
   ManageDlssOutput=1
   ```
   - `OptiScalerDlssOnly=1`：在独占 DLSS 输入配置下将内部后端调用绑定为 DLSS 输入；
   - `ManageDlssOutput=1`：允许面板读写 `Dx12Upscaler`、`UpscaleRatioOverrideEnabled`、`UpscaleRatioOverrideValue` 与 `volta_output.ini`。

按 `Home` 打开面板，将「接入方式」设为「自动检测」或「DLSS」后即可切换 **DLSS 超分**（修改后需重启游戏生效）：

| 面板选择 | 行为与说明 |
| :--- | :--- |
| **关闭** | 请求游戏以目标分辨率 1:1 渲染。仅当输入输出尺寸一致且纹理可直接复制时走 **Native 1:1 直通**（不做 XeSS 重建与时域抗锯齿，保留运动矢量与 NR）；否则自动回退至 XeSS 并在面板提示。 |
| **FSR** | 由游戏控制渲染尺寸，OptiScaler 通过 `VoltaFSR` 调用 AMD FFX 后端完成放大。 |
| **XeSS** | 由游戏控制渲染尺寸，OptiScaler 通过 XeSS 提供程序调用 Intel XeSS 后端完成放大。 |

> 即使选择「关闭」，仍需保留 XeSS 提供程序与后端库以建立上下文、响应能力查询及兜底处理非 1:1 帧。直通帧不做时域抗锯齿，若游戏继续抖动采样可能出现细节闪烁；需要游戏自带 TAA 时，建议直接在游戏内启用 TAA 并配合 Present 模式使用。面板中的「NR 分辨率」仅控制神经渲染推理尺寸，与超分渲染比例互相独立。

### 手动配合已有 OptiScaler

如果游戏中已自行配置 OptiScaler，可按实际后端选用对应提供程序（操作前请备份已有配置）：

- **XeSS 后端**：使用 `optional/OptiScaler/XeSS/volta_xess_provider.dll` 并在同级 `backend/` 放置 `volta_xess_backend.dll`，将 `OptiScaler.ini` `[Libraries]` 下的 `XeSSPath` 指向该提供程序的完整路径。此提供程序只上报后端，避免将 OptiScaler 内部 XeSS 调用误报为游戏输入。
- **FSR 后端**：将 `optional/OptiScaler/custom/VoltaFSR` 复制到 OptiScaler 的 `custom` 目录，在 `custom/VoltaFSR/ffx/backend/` 放入重命名后的 `volta_fsr_backend.dll`（源自 `amd_fidelityfx_upscaler_dx12.dll`），并在 `[Upscalers]` 中设置 `Dx12Upscaler=VoltaFSR`。
- **外层 NGX 嵌套**：当宿主明确支持指定 NGX 运行时路径时，可由宿主加载 `optional/NGX/volta_ngx.dll`，并在其 `backend/` 目录放入保留原名的 `OptiScaler.dll`（连同其配置与依赖）。切勿让 OptiScaler 反向加载同一个 NGX 适配器，也不要将 `nvngx_dlss.dll` 当作 NGX 运行时放入。

当外层 NGX 适配器与内层超分提供程序在同一线程、同一命令列表、同一输入尺寸下嵌套调用时，面板可同时识别游戏输入（如 `DLSS`）与实际后端（如 `XeSS`）。内层提供的深度可用于历史帧与超分后处理，无法回溯补给此前已执行的超分前处理。

---

## 手动部署独立适配器

若宿主（游戏插件系统、外部工具或自研渲染器）支持直接指定超分 DLL 的完整路径，可从标准发行包的 `optional/` 目录选用对应适配器。请始终保留游戏原件，将原版 DLL 的副本按表放入适配器同级的 `backend/` 子目录（适配器始终按自身所在目录查找 `backend/`，切勿将适配器自身作为后端）。

| 宿主调用的 D3D12 接口 | 适配器文件（`optional/` 下） | `backend/` 中需准备的后端副本 |
| :--- | :--- | :--- |
| AMD FidelityFX API（`ffxDispatch`） | `NativeFFX/volta_native_ffx.dll` | `backend/volta_fsr_backend.dll`（通常来自 `amd_fidelityfx_upscaler_dx12.dll`） |
| Intel XeSS-SR（`xessD3D12Execute`） | `XeSS/volta_xess.dll` | `backend/volta_xess_backend.dll`（来自 `libxess.dll`） |
| NVIDIA D3D12 NGX 运行时 | `NGX/volta_ngx.dll` | `backend/OptiScaler.dll`（保留原名）或兼容的 `backend/volta_ngx_backend.dll` |
| FSR 2.2.1（`ffxFsr2ContextDispatch`） | `FSR2/volta_fsr2.dll` | `backend/volta_fsr2_backend.dll`（对应版本独立 D3D12 效果库） |
| FSR 3.0.3（`ffxFsr3UpscalerContextDispatch`） | `FSR3/volta_fsr3.dll` | `backend/volta_fsr3_backend.dll`（对应版本独立 D3D12 超分效果库） |

> 仅凭游戏菜单中的「FSR 2」或「FSR 3」无法判断底层接口：若游戏加载 `amd_fidelityfx_upscaler_dx12.dll` 或 `amd_fidelityfx_dx12.dll`，应使用 **NativeFFX**。`FSR2` / `FSR3` 仅匹配上述精确结构体布局，混用其他版本会导致崩溃；上述适配器不包含帧生成或整套引擎插件。

### 手动部署步骤与验证

1. 先按[ReShade 插件指南](ReShade.md)完成 ReShade、`volta-dlss5.addon64` 与模型包安装，并在 Present 模式下确认 NR 正常工作。
2. 退出宿主，将选定的适配器解压到独立可写目录并放入对应后端副本，例如：
   ```text
   VoltaAdapters/
     XeSS/
       volta_xess.dll
       backend/
         volta_xess_backend.dll
   ```
3. 记录宿主原有库路径后，将宿主配置指向上述适配器的绝对路径，重启宿主并在画面设置中启用对应超分（仅把适配器放入 ReShade 目录不会接通超分调用）。
4. 按 `Home` 打开 **Volta DLSS 5**，选择「接入方式 → 自动检测」、「NR 执行位置 → 自动」、「模型历史帧 → 自动」，在实际游玩画面核对识别出的游戏输入、超分后端、超分尺寸以及深度/运动状态。

### 场景重投影与运动拖影处理

超分前处理低分辨率渲染输入，超分后处理放大后的场景；两者均在 Present 计算 NR 增量，并在下一帧通过运动矢量将增量投影到当前帧（底图为当前帧，仅增量延迟 1 帧）。投影时检查中心与四个插值点的深度以剔除跨深度表面增量，同时比较经预曝光校正的前后帧原色并在运动不连续边缘衰减增强强度，不可靠像素直接保留原画。

若角色边缘或快速运动物体出现可见拖影，可将接入方式保持在 **自动检测**，将执行位置改为 **Present · 滤镜前**，网络运行设为 **每帧**，模型历史帧设为 **自动**——即可在保留运动矢量的同时实现同帧增强（此时游戏已绘制的 HUD 也会经过 NR）。

---

## D3D12 技术约束与排查

### 资源、队列与着色器约束

- **队列与视图**：场景处理仅限 D3D12，每帧仅支持一个主视图，且超分命令列表必须提交到与呈现相同的 D3D12 直接队列。D3D11、独立异步计算队列、多视图或静态链接超分请使用 Present 模式。
- **场景纹理格式**：须为单采样 2D 纹理，支持 SDR（`RGBA8`、`BGRA8`、`RGB10A2` UNORM）及线性 HDR（`RGBA16F`、`R11G11B10F`）。超分前要求有效输入覆盖整张颜色纹理。
- **运动矢量与深度**：运动矢量支持 `RG16F` / `RG32F`；深度支持计算着色器可读的单采样 `R32_FLOAT`、`R32_TYPELESS`、`D32_FLOAT_S8X24_UINT` 与 `R32G8X24_TYPELESS`（后两者自动提取深度平面）。推荐输入处于 `NON_PIXEL_SHADER_RESOURCE`、输出处于 `UNORDERED_ACCESS`。XeSS 接口未提供近/远裁剪面时按无限远平面近似，存在深度起点偏移时自动跳过深度检测；NGX 适配器不推测深度状态。
- **NGX 输入资源状态**：仅在明确知晓宿主资源状态时使用 `volta_ngx.dll`。默认假定颜色与运动输入为 `NON_PIXEL_SHADER_RESOURCE`（`64`）、输出为 UAV；可在适配器同目录创建 `volta_ngx.ini`，通过 `[DX12] InputState` 设为 `64`（非像素着色器读）、`128`（像素着色器读）或 `192`（组合读）。
- **命令列表状态**：场景合成会在当前命令列表上绑定计算管线、根签名与根参数（不替换描述符堆），宿主与超分库须在后续绘制/计算前重新绑定自身状态。

### 常见问题排查

- **检测到超分接口，但实际仍运行在 Present**：插件会校验连续帧的提交队列与帧对应关系。若两次超分之间出现多次呈现、或超分命令未在呈现队列按时提交，本帧超分资源会被舍弃，自动模式无缝使用 Present；锁定不可用位置时会暂停 NR。
- **检测到运动矢量却提示使用零运动**：请先关闭游戏内帧生成再测试。帧生成插入的中间帧缺少对应的超分调度，插件为保证安全会放弃无法匹配的运动纹理。读档或加载界面期间超分暂停属正常现象，恢复游玩后会自动重建历史。
- **提示不支持 `R11G11B10F` 场景**：请确保 `vdlss_small.pack` 是由当前仓库的 `vdlss/export.py` 或模板工具生成的模型包（包含 `R11G11B10F` 共享内核），否则自动位置会回退至 Present。
- **未见增强效果或超分启动失败**：检查 `ReShade.log` 中的 `NR scene active` / `NR paused` 记录与宿主实际加载的 DLL 路径；若超分自身无法启动，请核对 `backend/` 文件名、x64 架构、版本及依赖库是否完整。
- **还原手动部署**：先在宿主中恢复原有库路径与超分设置，退出宿主后删除解压出的独立适配器目录即可。

---

## 接口依据与验证范围

- **接口参考**：[AMD FidelityFX API](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/upscalers/include/ffx_upscale.h)、[Intel XeSS D3D12](https://github.com/intel/xess/blob/de0fb9c1c510661c571164e1418ceca8101dab69/inc/xess/xess_d3d12.h#L22-L68)、[NVIDIA NGX](https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/include/nvsdk_ngx.h)、[AMD FSR 2.2.1](https://github.com/GPUOpen-Effects/FidelityFX-FSR2/blob/v2.2.1/src/ffx-fsr2-api/ffx_fsr2.h#L103-L149) 及 [OptiScaler FSR 3.0.3 描述符](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler/include/fsr3/ffx_fsr3upscaler.h#L175-L232)。
- **实机与自动化验证**：已在 Tesla V100 上通过真实 AMD FidelityFX DX12 `1.0.1.39157`（FSR 3.1.3 / 2.3.2）与 Intel XeSS `2.0.2.68` 的 D3D12 端到端回归（含 72 导出表校验、双倍超分、平面与反向 Z 深度遮挡、HUD 隔离与模拟 NGX 嵌套），并在《最后的生还者 第一部》4K 下实机验证了原生 FSR 运动输入、OptiScaler `ce7aba6e` 接管 DLSS → XeSS 2.0.2、`R11G11B10F` + `D32_FLOAT_S8X24_UINT` 深度超分前后回写以及 4K 原生 1:1 直通（关闭帧生成）。`FSR2` 与 `FSR3` 适配器通过模拟后端完成 ABI 与管线回归。
