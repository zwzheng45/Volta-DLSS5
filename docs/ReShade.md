# Volta DLSS 5 插件

在 Tesla V100 或 Titan V 上运行神经渲染。支持 64 位 D3D11 和 D3D12 游戏，画面可以是 SDR、HDR10 或 scRGB。请在允许加载插件的单机游戏中使用。

## 安装与确认

1. 在游戏的渲染设备上选择 Volta 显卡，安装 [ReShade](https://reshade.me/) 6.8.0 或更高版本的完整插件支持版。
2. 将 `volta-dlss5.addon64` 放到 ReShade 的插件目录，通常与游戏实际加载的 ReShade DLL 同级。用 [Small 模型生成器](ModelTool.md) 将本地逻辑权重或兼容旧包转换为 `vdlss_small.pack`，放在插件旁或 `%LOCALAPPDATA%\Volta-DLSS5\`。压缩包不含模型权重、ReShade、OptiScaler 和厂商运行库。
3. 按 `Home` 打开 **Volta DLSS 5**。确认面板显示 D3D11 或 D3D12、输出格式及推理耗时。先选 1280×720、每帧运行，按 `Ctrl+Alt+F11` 对比分屏。左半边保留原画面。
4. 新安装默认自动检测，运动矢量、深度和场景连续可用时才使用超分后场景。仅安装 ReShade 插件时会在滤镜之前处理最终画面。升级会沿用原来的位置设置。想使用游戏内的超分前后位置，请按[超分适配器指南](UpscaleAdapters.md)连接对应接口。

HDR 画面偏亮或偏暗时，将插件的“HDR 基准白”调到游戏设置中的 Paper White。D3D11 使用同一显卡上的 D3D12 共享纹理和围栏，要求驱动支持这些接口和单采样后台缓冲。

## 选择接入方式与执行位置

**怎样读面板**。“检测到的游戏输入”显示最近一秒内看到的超分接口，下一行显示 NR 实际使用的路径。游戏可以用 FSR 放大画面，同时由 NR 在 Universal Present 处理成品帧。帧生成、异步提交或不兼容的场景纹理都可能使超分数据无法连续使用。这时可以保留游戏自己的超分，选择“自动检测”和“自动”。左上角的推理耗时每半秒更新一次。

**接入方式**决定监听哪个游戏接口。选“自动检测”跟随已接通的接口。也可锁定 DLSS、FSR 或 XeSS，未收到匹配的调用时会暂停 NR。选 Universal Present 可忽略所有超分接口。让游戏使用 DLSS 输入、实际交给 FSR 或 XeSS 放大需要兼容的 OptiScaler 配置。只启用本插件不会解锁游戏菜单。原生 FSR 和 XeSS 由各自原有的运行库放大。

**DLSS 超分**在[专用接管配置](UpscaleAdapters.md)中提供“关闭 / FSR / XeSS”，修改后重启游戏生效。“关闭”请求原生分辨率直通并保留 NR 和运动输入，不做时域抗锯齿。如果游戏仍输出低分辨率或颜色纹理不兼容，就由 XeSS 放大。留意面板中实际的输入和输出尺寸。调整“NR 分辨率”只改变模型的处理尺寸。

| 希望得到的顺序 | NR 执行位置 | 条件 |
| --- | --- | --- |
| 低分辨率场景 → NR → 超分 → 滤镜 | 超分前 | D3D12，兼容适配器、颜色与运动纹理 |
| 超分 → NR → 游戏后续绘制 → 滤镜 | 超分后 | D3D12，兼容适配器、输出与运动纹理 |
| 最终画面 → NR → 滤镜 | Present · 滤镜前 | D3D11 或 D3D12 |
| 最终画面 → 滤镜 → NR | Present · 滤镜后 | D3D11 或 D3D12 |
| 部分滤镜 → NR → 其余滤镜 | Present · 自定义位置 | D3D11 或 D3D12，启用标记滤镜 |

例如想先加强场景深度，再让 NR 使用处理后的颜色，最后只加调色滤镜。将 `reshade-shaders\Shaders\VoltaDLSS5.fx` 放进 ReShade 的着色器搜索目录，重载并启用它，选择“Present · 自定义位置”，把 `VoltaDLSS5` 拖到深度滤镜和调色滤镜之间。标记本身不改变画面。缺少标记或滤镜未启用时，检查面板提示的实际位置。

**延迟与界面**。超分前后每帧推理一次，将前一帧的 NR 增量按当前运动矢量对齐，深度可用时剔除遮挡像素。只有增量延迟一帧，底图使用当前帧。首帧和历史重置帧直接使用原画。后画的 HUD 不经过 NR，之前已经画入场景的元素仍会受影响。Present 处理含游戏界面的最终帧，默认同帧推理，可选每两帧或三帧运行一次。三种 Present 位置都可以与已接入的超分接口一起使用。

**配置**。在 `ReShade.ini` 的 `[VOLTA-DLSS5]` 下，`Route` 的 0、1、2、3、4 分别对应自动、DLSS、FSR、XeSS、Universal Present。`Position` 的 0、1、2、3、4、5 分别对应滤镜前、滤镜后、自定义、超分前、超分后、自动。自动位置需要连续有效的运动矢量、深度和场景才能使用超分后。其余情况在滤镜前使用 Present，模型仍可使用有效的运动矢量。明确指定超分前或超分后时，无法执行就暂停。强制 Present 只支持 0、1、2，其他值按滤镜前处理。

## 可选的 OptiScaler FSR 提供程序

这条路径用于支持 [自定义 FFX 提供程序的 OptiScaler 版本](https://github.com/optiscaler/OptiScaler/blob/master/plugin_sdk/README.md#providers)。先确认原有 FSR 超分正常工作。没有这个扩展接口的版本可继续单独使用 ReShade 插件。

1. 将 `optional/OptiScaler/custom` 下的 `VoltaFSR` 文件夹复制到 OptiScaler 的 `custom` 目录。
2. 把自己可用的 FSR D3D12 超分库 `amd_fidelityfx_upscaler_dx12.dll` 复制到下图的 `backend` 子目录，**将副本改名为 `volta_fsr_backend.dll`**，避免与 OptiScaler 自带的同名库冲突。保留原件，避免覆盖已有的 DLL 和配置。测试用的 `test_fsr_backend.dll` 只用于自动化回归。

```text
OptiScaler 所在目录/
  custom/VoltaFSR/ffx/
    volta_fsr.dll
    backend/
      volta_fsr_backend.dll
```

3. 在 OptiScaler 中选择 `VoltaFSR`，或在已有的 `OptiScaler.ini` 的 `[Upscalers]` 下设置 `Dx12Upscaler=VoltaFSR`。重启游戏。在 ReShade 面板将“模型历史帧”设为“自动”。
4. 查看面板是否显示“正在使用运动矢量”或“正在使用运动矢量和深度遮挡检测”。也可以在 `ReShade.log` 搜索 `D3D12 motion vectors active` 和 `D3D12 depth rejection active`。对照检查时，可改为“零运动”或“关闭”。如果超分本身未启动，先换回原来的超分提供程序并检查 `backend` 内的文件。

该扩展将超分委托给 AMD 的 FFX 后端。它在超分时复制 RG16F 或 RG32F 运动纹理。若游戏同时提供可用的单采样 R32_FLOAT 或 R32_TYPELESS 深度，插件会在深度突变处丢弃上一帧的信息，减少物体移动时的残影。缺少兼容深度或深度内核时，仍可使用运动矢量。

运动和呈现须走同一条 D3D12 直接队列。运动输入丢失、资源不兼容、未安装适配器或模型包缺少运动内核时，网络按零运动处理历史。D3D11 也使用零运动历史。快速运动和界面边缘仍可能出现拖影。单独加载 VoltaFSR 时只能确认后端为 FSR，游戏输入可能显示“未检测到”，此时使用自动检测。

**验证范围**包括 V100 上的 D3D11 和 D3D12 测试程序、ReShade 6.8.0、真实 AMD FidelityFX DX12 1.0.1.39157 与 Intel XeSS 2.0.2.68 运行库。测试程序在 640×360 到 1280×720 的两倍超分下检查了输入、输出、HUD 和实际呈现的画面。《最后生还者 Part I》的 4K 实测覆盖了原生 FSR 运动输入、OptiScaler 接收 DLSS 后调用 XeSS、R11G11B10F 场景超分前后回写及原生直通。测试时关闭了游戏帧生成。新场景格式需要用新版模板重新生成模型包。

## 排查与卸载

- “模型包未找到”时，检查 `ReShade.ini` 中 `[VOLTA-DLSS5]` 的 `PackPath`。路径可以是绝对路径或相对插件的路径。旧版共享内核需按源码仓库的构建指南更新。
- “待命中”时，检查同一 D3D12 游戏是否已由 `dlss5.exe` 接管。只用插件时退出加载器后重启游戏。
- `Ctrl+Alt+F10` 开关效果，`Ctrl+Alt+F7` 显示统计，`Ctrl+Alt+F6` 导出诊断帧。诊断文件含实际游戏画面，仅保存在本地。
- 卸载前先还原宿主的库路径和 OptiScaler 的超分设置。退出游戏后移除本次放入的插件、标记滤镜和可选组件，保留已有的 ReShade 配置和预设。共享模型仍可供其他游戏使用。
