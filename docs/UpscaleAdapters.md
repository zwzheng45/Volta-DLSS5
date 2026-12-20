# D3D12 超分适配器

想先看神经渲染（NR）的效果，可以直接用 ReShade 插件的 **Universal Present**。想在游戏绘制界面前处理场景，或让 NR 使用游戏的运动矢量，再按本页选择适配器。

**先确认宿主能指定超分库的完整路径。** 宿主可以是游戏提供的插件系统、允许配置库路径的工具，或自己的渲染程序。它必须支持相应的 Windows x64 动态接口。只在允许加载插件的单机环境中使用。游戏只提供画质菜单、把算法静态编进程序、限制第三方模块或启用反作弊时，跳过这些可选适配器。不要改动游戏文件或绕过保护。

## 选一个与宿主接口匹配的目录

以下路径均相对于压缩包内的 `optional/`。用户自备能正常工作的原版运行库，保留原件，只给放进 `backend/` 的副本按表命名。适配器根据自身所在目录找后端。不要把适配器本身当作后端。

| 宿主实际调用的接口 | 宿主加载的文件 | 同目录下需准备的文件 |
|---|---|---|
| AMD FidelityFX API 的 D3D12 超分，入口为 `ffxDispatch` | `NativeFFX/volta_native_ffx.dll` | `backend/volta_fsr_backend.dll`，通常来自 `amd_fidelityfx_upscaler_dx12.dll` |
| Intel XeSS-SR，入口为 `xessD3D12Execute` | `XeSS/volta_xess.dll` | `backend/volta_xess_backend.dll`，来自 `libxess.dll` |
| DLSS 超分的 D3D12 NGX 运行时接口 | `NGX/volta_ngx.dll` | `backend/OptiScaler.dll` 保留原名，或用另一个兼容的 `backend/volta_ngx_backend.dll` |
| 旧版 FSR 2.2.1 的 `ffxFsr2ContextDispatch` | `FSR2/volta_fsr2.dll` | `backend/volta_fsr2_backend.dll`，对应版本的独立 D3D12 效果库 |
| 旧版 FSR 3.0.3 的 `ffxFsr3UpscalerContextDispatch` | `FSR3/volta_fsr3.dll` | `backend/volta_fsr3_backend.dll`，对应版本的独立 D3D12 超分效果库 |

游戏菜单中的“FSR 2”或“FSR 3”不能确定接口版本。若加载的是 `amd_fidelityfx_upscaler_dx12.dll`，先看 **NativeFFX**。旧版两项仅适用于上述精确接口，混用不同版本的参数布局可能导致崩溃。它们不提供帧生成、交换链或整套引擎插件。

## 安装与检查

1. 按[插件安装指南](ReShade.md)安装支持插件的 ReShade、`volta-dlss5.addon64` 和匹配的模型包。先用 Present 确认 NR 正常。游戏、超分和 NR 需要运行在同一块受支持的显卡上。
2. 退出宿主，把选中的目录解压到独立可写位置，放入自己的后端副本。以 XeSS 为例，目录可以是下图这样。

   ```text
   VoltaAdapters/
     XeSS/
       volta_xess.dll
       backend/
         volta_xess_backend.dll
   ```

3. 记下宿主原来的库路径。用它提供的配置项指定表中**宿主加载的文件**的绝对路径，重新启动，再打开游戏里的对应超分。仅把 DLL 放到 ReShade 插件目录不会接通超分调用。
4. 按 `Home` 打开 **Volta DLSS 5**，先选“接入方式 → 自动检测”“NR 执行位置 → 自动”“模型历史帧 → 自动”。在实际游玩画面查看“游戏输入”“超分后端”和执行位置。切换分辨率、重新载入场景后，第一帧会重新建立历史。
5. 自动模式在运动矢量、深度和场景连续可用时选择超分后。缺少深度时退回 Present 滤镜前，模型仍可使用有效的运动矢量。锁定某个接口或指定“超分前 / 超分后”时，如果指定条件不满足，面板会提示暂停 NR。要恢复通用处理，切回“自动检测”和“自动”，或选 **Universal Present**。

超分前处理较低分辨率的输入，超分后处理放大后的场景。两者都把上一帧算出的画面变化量按运动矢量投影到当前帧，变化会延迟一帧。插件检查重投影中心和四个插值点，排除来自另一深度表面的增量。它也会比较预曝光校正后的两帧原色，并在运动矢量不连续处降低增强强度。没有可靠匹配时保留当前像素。

**人物边缘出现拖影时**，将接入方式保留在「自动检测」，把执行位置改为「Present · 滤镜前」，网络运行选「每帧」，模型历史帧选「自动」。这样可以同帧增强并保留运动输入，游戏已经绘制的界面也会参与处理。切换「模型历史帧」只改变模型输入，超分前后仍需用运动矢量对齐上一帧的增量。

## 使用 OptiScaler 时

以下说明适用于支持[自定义提供程序的 OptiScaler 10 开发版](https://github.com/optiscaler/OptiScaler/blob/ce7aba6e9f4404689314e3dffe866806b3f44e5d/OptiScaler/misc/CustomProviders.h)。请先备份自己的设置。[v0.9.5 维护版](https://github.com/optiscaler/OptiScaler/releases/tag/v0.9.5) 的扩展接口有所不同。

- **已有 OptiScaler，想选用 XeSS 后端**。使用 `optional/OptiScaler/XeSS/volta_xess_provider.dll`，在旁边的 `backend/` 放入自己的 `volta_xess_backend.dll`。在已有 `OptiScaler.ini` 的 `[Libraries]` 下，把 `XeSSPath` 设为 `volta_xess_provider.dll` 的完整路径，再选择 XeSS 作为 D3D12 超分后端。该选项控制 [OptiScaler 加载的 XeSS 库](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler/proxies/XeSS_Proxy.h#L223-L258)。这个版本只上报后端，避免把内部 XeSS 调用误报为游戏输入。
- **已有 OptiScaler，想选用 FSR 后端**。主说明中的 `optional/OptiScaler/custom/VoltaFSR/ffx/volta_fsr.dll` 是单独的 [自定义 FFX 提供程序](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/plugin_sdk/README.md#providers)。它能确认后端是 FSR，游戏输入可能显示“未检测到”。表中的 NativeFFX 用于游戏直接调用 FFX 的情况。
- **宿主明确支持选择 NGX 运行时**。由宿主加载 `volta_ngx.dll`，再由它调用 `backend/OptiScaler.dll` 的 [D3D12 NGX 入口](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler/inputs/NVNGX_DLSS_Dx12.cpp#L1131-L1149)。保留 [OptiScaler.dll 的文件名](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler/dllmain.cpp#L829-L845)及其配置和依赖。若两种 NGX 后端文件都存在，优先加载它。不要让 OptiScaler 再反向加载同一个 NGX 适配器。不要把 `nvngx_dlss.dll` 当作 NGX 运行时。

游戏输入和实际超分后端可以不同。例如外层 NGX 收到 DLSS 超分请求，内层 OptiScaler 选择 XeSS，两层适配器须在同一线程、同一命令列表、同一输入尺寸下嵌套调用，面板才能同时确认 DLSS 输入和 XeSS 后端。内层提供的深度可用于历史帧和超分后处理，无法补给已经执行的超分前处理。仅选择 NR 的“DLSS”无法让游戏开放 DLSS 选项，也不会给显卡增加原生 DLSS 支持。

若希望 OptiScaler 只接管游戏的 DLSS 输入，可在它直接接收游戏请求的配置下，将 [`[Inputs]`](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler.ini#L532-L586) 的 `EnableDlssInputs` 设为 `true`，将 `EnableXeSSInputs`、`EnableFsr2Inputs`、`EnableFsr3Inputs`、`EnableFfxInputs` 设为 `false`。同时确认 `[Libraries]` 未将游戏的库路径重定向。这样绕过 OptiScaler 的原生 FSR 和 XeSS 调用也会绕过它的自定义提供程序。要从这些调用取场景数据，仍需宿主显式加载对应适配器。

### 在面板选择 DLSS 接管后的处理方式

这是可选的专用配置。先确认游戏能通过 OptiScaler 接受 DLSS 输入。游戏本身调用 FSR 或 XeSS 时，这里的选项不会替换它使用的算法。

1. 按上一节设置仅接收 DLSS 的五个 `[Inputs]` 开关。请把 `OptiScaler.ini` 放在 Volta 插件旁，使用下方目录。把发行包的 `optional/OptiScaler/XeSS/volta_xess_provider.dll` **副本**命名为下方的 `libxess.dll`。把原版 Intel 库的副本放在它的 `backend` 下。FSR 目录按[安装说明](ReShade.md)准备。
2. 在 `OptiScaler.ini` 的 `[Libraries]` 把 `XeSSPath` 设为下方 `OptiScaler/libxess.dll` 的绝对路径。在 `[Upscalers]` 设 `Dx12Upscaler=xess`。保持自定义画质倍率和输出二次缩放关闭。若另有倍率覆盖，请先备份。
3. 在 `ReShade.ini` 的 `[VOLTA-DLSS5]` 设 `OptiScalerDlssOnly=1` 和 `ManageDlssOutput=1`。前者允许插件根据上述独占配置把内部后端调用标记为 DLSS。后者允许在选择时写入 `Dx12Upscaler`、`UpscaleRatioOverrideEnabled`、`UpscaleRatioOverrideValue` 和 `volta_output.ini`。默认均关闭。

```text
volta-dlss5.addon64
OptiScaler.ini
OptiScaler/
  libxess.dll
  backend/volta_xess_backend.dll
  custom/VoltaFSR/ffx/volta_fsr.dll
  custom/VoltaFSR/ffx/backend/volta_fsr_backend.dll
  volta_output.ini  (首次切换时自动创建)
```

按 Home，在“接入方式”选择“自动检测”或“DLSS”，再设置 **DLSS 超分**。切换后需要重启游戏，面板中的“超分后端”和尺寸反映实际运行状态。接入方式切换、NR 开关与 NR 执行位置可以在游戏中调整。

| 选择 | 分辨率与处理 |
|---|---|
| 关闭 | 请求游戏按输出尺寸渲染。只有输入输出同尺寸且可复制时才使用 Native 1:1，保留运动输入和 NR。否则由 XeSS 处理并提示。 |
| FSR | 游戏决定渲染尺寸，OptiScaler 使用 VoltaFSR 调用 AMD 后端。 |
| XeSS | 游戏决定渲染尺寸，OptiScaler 使用 XeSS 提供程序调用 Intel 后端。 |

关闭超分仍需 XeSS 提供程序和运行库来建立上下文、查询能力并处理需要缩放的帧。直通帧不执行 XeSS 重建，游戏可能仍会为时域抗锯齿抖动采样，细节可能闪烁。需要游戏自带 TAA 时请直接在游戏中选择 TAA，配合 Present 使用。NR 分辨率只影响推理工作量，独立于游戏的渲染尺寸。

## 图形接口限制与排查

- **能检测到 FSR，为什么还在用 Present？** 插件会先检查连续帧的提交队列，再使用运动矢量和场景纹理。如果两次超分之间多次呈现画面，或者命令列表没有在呈现队列上按时提交，插件会放弃这一帧的超分资源。界面最多保留一秒的接口名称。自动模式继续处理成品帧，锁定不可用的位置则暂停。
- **出现 R11G11B10F 提示**。这是游戏内部的场景纹理格式。请用新版[模型生成器](ModelTool.md)从旧包重新生成模型包。旧包使用自动位置时会回退到 Present。
- **检测到运动却显示零运动**。先关掉游戏帧生成再测试。插入的帧可能没有对应的超分调用，插件会放弃不能安全匹配的运动纹理。读档时游戏可能暂时停止超分，恢复后会重新建立历史。

- **命令列表状态**。场景合成会设置计算管线、根签名和根参数，不更换描述符堆。宿主及超分库须在之后的绘制或计算前重新绑定所需状态。依赖命令列表保留旧状态的宿主请使用 Present。

- **队列和纹理**。场景处理限 D3D12，同一帧应有一个主视图，超分命令须在呈现所用的直接队列上提交。D3D11、独立计算队列、多视图或静态链接场景建议用 Present。场景纹理须为单采样 2D。支持 SDR 的 RGBA8、BGRA8、RGB10A2 UNORM，或线性 HDR 的 RGBA16F、R11G11B10F。超分前要求输入覆盖整张颜色纹理。
- **运动和深度**。场景处理需要 RG16F 或 RG32F 运动矢量。推荐输入为 `NON_PIXEL_SHADER_RESOURCE`、输出为 `UNORDERED_ACCESS`。深度须为计算着色器可读的单采样 R32_FLOAT、R32_TYPELESS、D32_FLOAT_S8X24_UINT 或 R32G8X24_TYPELESS。后两者仅提取深度平面。手动指定超分前后时，缺少深度仍可用运动矢量和原色比较，面板会提示缺少深度保护。XeSS 没有提供远近裁剪距离，按无限远平面近似，深度起点有偏移时跳过。NGX 适配器不推测深度状态。
- **NGX 状态**。只有宿主明确告知状态时才使用 NGX 适配器。默认假定颜色和运动输入状态值为 `64`，输出为 UAV。适配器同目录下的 `volta_ngx.ini` 可用 `[DX12]` 的 `InputState` 声明非像素着色器读取（`64`）、像素着色器读取（`128`）或组合读取（`192`）。状态声明不会改变游戏资源，插件不接受的状态会回退。无法确认输入状态时请使用 Present。
- **没看到效果**。看 `ReShade.log` 中是否有 `NR scene active` 或 `NR paused`，再检查当前宿主实际加载的路径。出现“正在建立场景历史”后始终没有变化，先试自动模式。超分本身启动失败时，检查后端文件名、架构、依赖与版本。缺少后端时适配器无法执行超分。
- **恢复**。先在宿主中还原原有库路径和超分选择，退出宿主后移除本次解压的独立目录。无需改动游戏原件。

## 接口依据与验证范围

接口布局依据 [AMD FidelityFX API](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/upscalers/include/ffx_upscale.h)、[Intel XeSS D3D12](https://github.com/intel/xess/blob/de0fb9c1c510661c571164e1418ceca8101dab69/inc/xess/xess_d3d12.h#L22-L68)、[NVIDIA NGX](https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/include/nvsdk_ngx.h)、[AMD FSR 2.2.1](https://github.com/GPUOpen-Effects/FidelityFX-FSR2/blob/v2.2.1/src/ffx-fsr2-api/ffx_fsr2.h#L103-L149) 和 [OptiScaler 保存的 FSR 3.0.3 描述符](https://github.com/optiscaler/OptiScaler/blob/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler/include/fsr3/ffx_fsr3upscaler.h#L175-L232)。

V100 上的《最后生还者 Part I》实测覆盖了游戏原生 FSR 运动输入，以及 OptiScaler 10 预览版 ce7aba6e 接收 DLSS 后调用 XeSS 2.0.2 的路径。4K 输出、DLSS 性能档时，场景输入为 1920×1080，超分前和超分后都能应用 NR 增量。关闭超分时实测为 3840×2160 直通。测试关闭了帧生成。游戏提供的深度格式为 D32_FLOAT_S8X24_UINT，可在面板中分别检查场景和模型有没有启用深度检测。

独立 D3D12 测试使用模拟 NGX 入口调用真实 FSR 或 XeSS，检查重复增强、原始输入和 HUD 像素。旧 FSR2 和旧 FSR3 仅通过模拟后端测试。
