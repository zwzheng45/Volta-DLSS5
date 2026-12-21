# Volta-DLSS5

**简体中文** | [English](README.en.md)

 [**一键整合包可在 Release 中获取**](https://github.com/zwzheng45/Volta-DLSS5/releases)  · [快速开始](#快速上手) · [从源码构建](#从源码构建打包与回归测试)

在 **NVIDIA Volta（`sm_70` / Tesla V100、Titan V）** 架构上原生运行 **DLSS 5（Neural Rendering，`nvngx_dlssnr.dll` 310.9.16 Small 31-block）** 的独立 CUDA 推理引擎与 Windows D3D11 / D3D12 游戏集成框架。

- **原生 Volta `sm_70` Tensor Core 引擎**：手写 WMMA（`m16n16k16` / `m32n8k16`）分块矩阵乘、融合窗口注意力与 FP16x2 向量化算子，结合 CUDA Graph 静态捕获；在 Tesla V100 上以 **3.7–15.9 ms**（`640×360` 至 `1920×1080`）完成全网推理，对比 NVIDIA 官方参考输出 **PSNR 48.4 dB**（相关性 `0.9966`）。
- **零拷贝显存桥接与原生 HDR**：通过 D3D12 共享提交堆与共享围栏（`ID3D12Fence`）在显存内完成降采样、神经渲染、Delta 合成与 OSD 绘制（D3D11 通过同卡 D3D12 共享纹理接入）；原生支持 SDR、HDR10（PQ / BT.2020）与 scRGB，完整保留高光与广色域色彩。
- **ReShade 插件与图形化安装器**：[`volta-dlss5.addon64`](native/addon.cpp) 支持 D3D11 / D3D12、中英双语面板、滤镜前/后/自定义标记位置（[`VoltaDLSS5.fx`](native/VoltaDLSS5.fx)），提供 NR 皮肤、1–4 遍多遍处理、逐遍外观控制、编辑强度与多遍增量调节；配套 [`Volta-Setup.exe`](docs/ReShade.md#用安装器部署) 支持自动检测、原文件备份、检查修复与一键卸载。
- **D3D12 超分适配器与运动/深度重投影**：自动或手动接入 OptiScaler（DLSS → XeSS / FSR / 原生 1:1 直通）以及游戏原生 FSR / XeSS，支持场景运动矢量、深度遮挡检测及超分前/超分后 NR。
- **零目录改动外部注入与零注入备选**：[`dlss5.exe`](native/loader.cpp) 支持以 `HOOK` / `DIRECT` 模式挂载 [`voltanr_hook.dll`](native/hook.cpp) 或外部 `ReShade64.asi`，不修改游戏目录任何文件；另提供基于 DXGI Desktop Duplication 的零注入桌面覆盖层 [`voltanr.exe`](native/voltanr.cpp)。
- **零运行时依赖与本地模型构建**：推理运行时仅动态加载 `nvcuda.dll`，无需安装 CUDA Toolkit 或 Python；提供纯 CPU 本地转换工具 [`model_tool.exe`](docs/ModelTool.md)，从用户自备权重生成并校验 `vdlss_small.pack`。

### 相关文档

| 文档 | 内容 |
| :--- | :--- |
| [ReShade 插件与安装指南](docs/ReShade.md) | 图形化安装器、检查修复与卸载、外部注入、外观与多遍调节、执行位置与 `ReShade.ini` 完整配置项 |
| [D3D12 超分适配器指南](docs/UpscaleAdapters.md) | 自动检测原生 FSR / XeSS 与 OptiScaler DLSS 接管、面板输出切换、手动适配器部署与接口规格 |
| [本地模型包生成指南](docs/ModelTool.md) | 使用 `model_tool.exe` 与无权重模板 `vdlss_small.vdt` 在本机 CPU 上构建与校验 Small 模型包 |

---

## 目录

- [背景与系统架构](#背景与系统架构)
- [核心技术实现](#核心技术实现)
- [性能与精度基准](#性能与精度基准)
- [快速上手](#快速上手)
- [命令行参数与热键](#命令行参数与热键)
- [从源码构建、打包与回归测试](#从源码构建打包与回归测试)
- [目录结构](#目录结构)
- [已知限制与故障排查](#已知限制与故障排查)
- [免责声明与许可证](#免责声明与许可证)

---

## 背景与系统架构

### 为什么需要独立的 Volta 引擎

1. **硬件指令差异**：面向 Ampere 及更新架构的 `nvngx_dlssnr.dll` 内核依赖 `mma.sync.aligned.m16n8k16` 与 `cp.async` 指令；Volta（`sm_70`）Tensor Core 仅支持 `wmma` 且无原生 FP8 硬件单元，必须重写适配 `sm_70` 的算子、权重排布与执行图。
2. **游戏端集成缺口**：绝大多数现有游戏未原生调用 NGX Feature 18（Neural Rendering），需要借助 ReShade 插件、D3D12 超分适配器、进程内 SwapChain Hook 或外部覆盖层将神经渲染嵌入画面管线。

### 系统管线总览

```mermaid
flowchart LR
    subgraph Offline["离线构建 (CUDA 12.4 ptxas / 本地 CPU 模板转换)"]
        W["Small 逻辑权重<br/>safetensors"] --> P["Volta Fragment 排布<br/>+ GEMM 图内调优"]
        K["sm_70 CUDA 内核<br/>kernels/*.cu"] --> P
        P --> PACK["单文件模型包<br/>vdlss_small.pack (~252 MiB)"]
    end

    subgraph Entry["游戏接入方式 (三选一)"]
        R["ReShade 插件 (推荐)<br/>volta-dlss5.addon64<br/>D3D11 / D3D12 + 超分适配器"]
        H["轻量化注入加载器<br/>dlss5.exe + voltanr_hook.dll<br/>零游戏目录改动 (D3D12)"]
        O["外部桌面覆盖层<br/>voltanr.exe<br/>零进程注入 (无边框窗口)"]
    end

    subgraph Runtime["Volta 运行时 (显存零拷贝)"]
        B["D3D12Bridge / D3D11Bridge<br/>共享堆 + 共享围栏 + HDR / 场景重投影"]
        E["vdlss C++ 运行时<br/>CUDA Driver API + CUDA Graph (sm_70)"]
        PACK --> E
        B <-->|"显存内零拷贝 + 异步围栏同步"| E
        B --> OUT["原位写回目标缓冲 / 呈现输出"]
    end

    R --> B
    H --> B
    O --> E
```

### 三种接入方式对比

| 特性 | ReShade 插件（推荐） | `dlss5.exe` + `voltanr_hook.dll` | `voltanr.exe` 外部覆盖层 |
| :--- | :---: | :---: | :---: |
| 图形接口 | D3D11 / D3D12 | D3D12 | 任意（无边框窗口桌面捕获） |
| HDR 支持 | SDR / HDR10 / scRGB | SDR / HDR10 / scRGB | 仅 SDR |
| 修改游戏目录 | 常规部署写入游戏目录；也可用 `dlss5.exe --reshade` 外部注入 | 不修改游戏目录 | 不修改游戏目录 |
| 游戏内交互界面 | ReShade 完整中英双语面板 + 滤镜排序 | 快捷键 + 轻量 OSD | 快捷键 + 轻量 OSD |
| 外观与多遍控制 | 风格、局部色调、结构、NR 皮肤、1–4 遍多遍处理、编辑强度、多遍增量 | 风格、局部色调、结构、强度、复用周期 | 风格、局部色调、结构、强度、平滑/精确模式 |
| D3D12 超分适配器与运动/深度 | 支持（OptiScaler DLSS / 原生 FSR / 原生 XeSS、超分前/后） | 无（零运动历史） | 无（零运动历史） |
| 适用场景 | 日常单机游戏主力方案、滤镜联动、超分管线接入 | 极简 D3D12 挂载、测试基准或需要外部注入的场合 | 不允许任何进程内 DLL 加载的无边框窗口游戏 |

---

## 核心技术实现

### 1. Volta `sm_70` Tensor Core 内核簇（`kernels/`）

- **双 WMMA GEMM 路径**：
  - [`gemm16.cu`](kernels/gemm16.cu)：基于 `wmma m16n16k16` 的 CTA 共享内存分块 GEMM，包含寄存器预取、无 Bank 冲突的 `16×24` `union` 写回缓冲、融合逐通道残差（`R * Dvec`）、门控激活、4-bit 舍入及 Split-K 归约（`gemm16_reduce`）。
  - [`gemm.cu`](kernels/gemm.cu)：基于 `wmma m32n8k16` 与离线预排布 Operand-B Fragment（[`pack.py`](vdlss/pack.py)）的寄存器分块内核，负责窄矩阵及深层小 token 矩阵乘法。
  - 各全连接层的内核与分块选择由 [`tune.py`](vdlss/tune.py) 在 CUDA Graph 内以设备侧事件实测并固化到 [`gemm_tuning.json`](vdlss/gemm_tuning.json)。
- **融合注意力与 FFN**：
  - [`win32.cu`](kernels/win32.cu)：32-token 局部窗口自注意力与流式 FFN 融合，单次 `__syncthreads()` 复用 8 KB 共享内存，寄存器压至 95–96 个（0 溢出）。
  - [`ffn.cu`](kernels/ffn.cu)：多 Warp 协作共享内存加载与 32 通道分块流式计算（`branch_expand` / `split_group`），消除大分组下的局部内存溢出。
  - [`attn.cu`](kernels/attn.cu) 与 [`common.cuh`](kernels/common.cuh)：4 路交错窗口/全局注意力、合并访存 `gkv_prep`，以及基于 Volta 原生 `HSET2/HADD2/HFMA2/HMUL2` 的 FP16x2 Softmax 与 E4M3 量化辅助函数。
- **帧前后处理与多遍外观控制**（[`frame.cu`](kernels/frame.cu)、[`shared.cu`](kernels/shared.cu)）：
  - `frame.cu` 负责 16 通道网络输入构建（确定性高斯噪声、色彩、时序历史、风格/色调/结构/皮肤控制通道）及多遍推理中的编辑强度缩放与多遍增量合成；ReShade 插件将外观增强内核直接内嵌到 `.addon64` 中。
  - `shared.cu` 直接在显存内完成盒滤降采样、HDR ↔ SDR 色彩映射、运动场累计与深度遮挡检测、Delta 双线性上采样合成、分屏白线与 OSD 混合，支持 `BGRA8`、`RGBA8`、`R10G10B10A2`、`RGBA16F` 与 `R11G11B10F`。

### 2. 零依赖 C++ 推理运行时（`native/vdlss.cpp`）

- 仅通过 `LoadLibraryW("nvcuda.dll")` 动态解析 CUDA Driver API（[`cuda_api.h`](native/cuda_api.h)），运行阶段不依赖 CUDA Toolkit。
- 切换推理分辨率（`vd_select`）时将 31-block 网络的 160+ 个内核捕获为 **CUDA Graph**（`cuStreamBeginCapture_v2` → `cuGraphLaunch`），大幅降低 CPU 调度开销。
- 通过 `cuImportExternalMemory` / `cuImportExternalSemaphore` 实现 D3D12 与 CUDA 纯 GPU 侧同步，并内置看门狗线程（[`d3d12_bridge.cpp`](native/d3d12_bridge.cpp)）防止异常情况下队列死锁。

### 3. HDR 色彩管线（`kernels/shared.cu`）

官方网络仅接受显示参考的 SDR sRGB 输入，因此 HDR 画面在显存前后处理阶段完成无损往返映射，网络本身保持不变：

- **线性化与归一化**：HDR10 执行 ST.2084 解码并从 BT.2020 转换至 BT.709，scRGB 直接读取线性值；除以基准白（默认 203 尼特，对应游戏内的 Paper White），得到以白为 `1.0` 的线性光。
- **高光柔压缩**：取三通道最大值 `m`；`m ≤ 0.75` 的像素原样保留，更亮的高光按 $0.75 + 0.25 \cdot (1 - e^{-4(m - 0.75)})$ 等比压缩至 `1.0` 以内，保持色相不变，再编码为 sRGB 降采样送入网络。
- **还原与写回**：网络输出的 Delta 叠加到 SDR 画面并解码回线性光后，乘回压缩比例恢复原始高光亮度，并将 BT.709 色域外的负分量原样加回，再编码回 PQ / BT.2020 或 scRGB。Delta 为零的像素按位写回原值。
- **性能开销**：4K HDR10 下 `1920×1080` 推理为 53.7 fps，同条件 SDR 为 58.0 fps，PQ 编解码每帧约增加 1.4 ms。

### 4. ReShade 插件与会话架构（`native/addon.cpp`、`nr_session.cpp`、`d3d11_bridge.cpp`）

- **D3D11 / D3D12 统一接入**：D3D12 直接对接真实交换链与命令队列；D3D11 通过 [`d3d11_bridge.cpp`](native/d3d11_bridge.cpp) 在同卡创建 D3D12 设备，经共享纹理与围栏将第 0 号后台缓冲送入同一套推理管线（需 `ID3D11Device5` / `ID3D11DeviceContext4` 及单采样后台缓冲）。
- **三种 Present 滤镜位置**：支持在 ReShade 滤镜前（`present`）、滤镜后（`reshade_finish_effects`）或任意滤镜之间（紧随不绘制像素的空标记滤镜 [`VoltaDLSS5.fx`](native/VoltaDLSS5.fx)）执行。运行中关闭滤镜时自动在 `reshade_present` 补做，确保无漏帧。
- **会话与 ABI 解耦**：[`NrSession`](native/nr_session.h) 统一管理模型后台加载、交换链选择、GPU LUID 与色彩空间校验；[`reshade_shim.h`](native/reshade_shim.h) 规避了 MSVC（ReShade）与 llvm-mingw 在按值返回结构体时的 ABI 差异。
- **与 Hook 共存保护**：当同一游戏已由 `dlss5.exe` / `voltanr_hook.dll` 接管时，插件自动进入待命状态，避免重复处理。

### 5. D3D12 超分适配器、运动矢量与深度重投影（`native/nr_scheduler.cpp`、`scene_apply.cpp`）

- **多超分接口适配**：通过 [`upscale_frame.h`](native/upscale_frame.h) 汇总来自 OptiScaler（DLSS → XeSS / FSR / 原生 1:1 直通）以及原生 FSR（`volta_native_ffx.dll`）、原生 XeSS（`volta_native_xess.dll`）的渲染输入、输出、运动矢量与深度纹理。同一线程的嵌套调用自动合并为一份场景数据。
- **超分前 / 超分后场景处理**：[`scene_apply.cpp`](native/scene_apply.cpp) 在 Present 阶段由 CUDA 计算增量，下一帧利用运动矢量与可用深度将增量重投影到当前场景（底图为当前帧，仅 NR 增量延迟 1 帧）。超分之后绘制的 HUD 不进入场景推理；超分前/后均可处理 SDR 与线性 HDR（`RGBA16F`、`R11G11B10F` 经预曝光映射）。
- **运动矢量与深度遮挡检测**：支持 `RG16F` / `RG32F` 运动矢量（含抖动差值校正）及单采样 `R32_FLOAT` / `R32_TYPELESS` / `D32_FLOAT_S8X24_UINT` / `R32G8X24_TYPELESS` 深度。重投影时检查中心与四邻域深度，并比较前后帧原色以在运动边缘抑制伪影；若逆深度差超过较大值的 10% 且大于 `1e-6`，或运动越界、镜头重置时，自动舍弃失效历史。

### 6. 轻量化注入加载器与纯 COM VTable Hook（`native/loader.cpp`、`hook.cpp`）

- **纯 COM VTable 挂载**：不修改 `dxgi.dll` / `D3D12Core.dll` 代码段，不使用 RWX 跳板，兼容 D3D12 Agility SDK，可稳定挂载在 NVIDIA Streamline（`sl.interposer.dll`）下方。
- **零静态图形依赖**：`voltanr_hook.dll` 不静态链接 `d3d12.dll`、`dxgi.dll` 或 `nvcuda.dll`，在全局 `WH_CBT` 钩子经过非目标进程时不做任何初始化即返回。
- **三级 CommandQueue 解析**：优先从 `CreateSwapChain*` 与 `ResizeBuffers1` 精确捕获呈现队列，热挂载到运行中游戏时自动回退至同设备 `ExecuteCommandLists` 观测。
- **跨完整性级别 IPC 与外部 ReShade 注入**：通过带 SDDL 安全描述符的 `Local\VoltaNRHookConfig`（[`hook_ipc.h`](native/hook_ipc.h)）实现提权加载器与游戏通信及日志实时镜像；同时支持 `--reshade` 以 `DIRECT` 模式直接将外部 `ReShade64.asi` 注入目标游戏，实现完全不修改游戏目录的 ReShade 插件体验。

---

## 性能与精度基准

**测试平台**：NVIDIA Tesla V100-SXM2-32GB（1530 MHz / 300 W，WDDM，Driver 582.99）

### 1. 纯 CUDA 推理耗时与精度（`vdcli.exe`，设备中位耗时，含上传与回读）

| 帧推理分辨率 | 网络实际尺寸 | 设备中位耗时 | 理论推理上限 | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| `640×360` | `640×384` | **3.7 ms** | ~270 fps | 默认档位 |
| `960×540` | `960×576` | **5.7 ms** | ~175 fps | 默认档位 |
| `1280×720` | `1344×768` | **8.5 ms** | ~118 fps | 默认档位 |
| `1600×900` | `1600×960` | **12.3 ms** | ~81 fps | 默认档位 |
| `1920×1080` | `1920×1088` | **15.9 ms** | ~63 fps | 默认档位 |
| `1024×576` | `1024×576` | **5.9 ms** | ~169 fps | 可选 64 对齐（无镜像填充，严格 16:9） |
| `1152×640` | `1152×640` | **6.9 ms** | ~145 fps | 可选 64 对齐（无镜像填充） |
| `1280×704` | `1280×704` | **7.8 ms** | ~128 fps | 可选 64 对齐（无镜像填充） |
| `1600×896` | `1600×896` | **11.8 ms** | ~85 fps | 可选 64 对齐（无镜像填充） |

- **数值精度**（`test_engine.py small 640x360`，对比 NVIDIA 官方参考输出）：**PSNR = 48.4 dB**，效果相关性 **0.9966**。
- **C++ / Python 一致性**（`test_native.py small 1280x720` / `1920x1080`）：逐像素 **100.00% 完全一致（最大误差 0/255）**。

### 2. D3D12 零拷贝桥接吞吐（`fakegame12.exe`）

| 后台缓冲规格 | 推理分辨率 | 实测帧率 | 像素一致性 |
| :--- | :---: | :---: | :---: |
| `1920×1080` (`RGBA8` SDR) | `640×360` | **223.5 fps** | 100.0000% |
| `1920×1080` (`RGB10A2` SDR) | `960×540` | **164.5 fps** | 100.0000% |
| `1920×1080` (`RGB10A2` SDR) | `1280×720` | **122.0 fps** | 100.0000% |
| `3840×2160` (`BGRA8` SDR) | `1600×900` | **73.6 fps** | 100.0000% |
| `3840×2160` (`RGB10A2` SDR) | `1920×1080` | **58.0 fps** | 100.0000% |
| `3840×2160` (`RGB10A2` HDR10) | `1920×1080` | **53.7 fps** | 100.0000% |

### 3. 4K 游戏实机验证（`3840×2160`, `DXGI_FORMAT_R10G10B10A2_UNORM`）

| 游戏 | 注入方式 | 4K 实机帧率与纯网络耗时 |
| :--- | :--- | :--- |
| **美末1** | ReShade 6.8.0（原生 FSR / OptiScaler DLSS → XeSS / 原生 1:1 直通 / 场景超分前后）及 `dlss5.exe --mode hook` | `1280×720`: 8.0 ms / **42–46 fps**<br/>`1600×900`: 11.7 ms / **35–38 fps**<br/>`1920×1080`: 14.8 ms / **28–32 fps** |
| **白银之城** | `dlss5.exe` (`DIRECT`) / 外部 ReShade 注入 | `640×360`: 4.1 ms / **52–61 fps**<br/>`1280×720`: 8.0 ms / **40–52 fps**（`reuse 1/2–1/3`: **48–64.5 fps**）<br/>`1920×1080`: 14.8 ms / **33.5–47 fps** |
| **异环** | `dlss5.exe` (`DIRECT`) / 外部 ReShade 注入 | `960×540`: 5.9 ms<br/>`1280×720`: 8.0 ms / **30–47 fps**<br/>`1600×900`: 11.7 ms / **36–37 fps**（`reuse 1/2`）<br/>`1920×1080`: 14.8 ms / **34.5–37.5 fps**（`reuse 1/2–1/3`） |

---

## 快速上手

### 前置条件

1. **硬件与系统**：Windows 10/11 x64，NVIDIA Volta（`sm_70`）GPU（Tesla V100 / Titan V）及官方 WDDM 驱动。
2. **计算卡渲染首选项**：若使用无视频输出的 Tesla V100（通过核显或副卡输出画面），请在 Windows「设置 → 系统 → 屏幕 → 显示卡」中将目标游戏主程序设为**高性能 GPU（Tesla V100）**；也可参考或运行 [`scripts/setup_v100_gpu.ps1`](scripts/setup_v100_gpu.ps1)（加 `-Undo` 可撤销）。
3. **模型包准备**：本仓库不含专有模型权重。请使用自备的 Small 31-block 逻辑权重通过[本地模型包生成指南](docs/ModelTool.md)（或 `Volta-Setup.exe` / `vdlss/export.py`）生成 `vdlss_small.pack`。
4. **HDR 设置**：SDR、HDR10 与 scRGB 均直接支持，无需关闭游戏 HDR（不支持 HLG）。开启 HDR 时将「HDR 基准白」设为游戏中的 Paper White（默认 203 尼特）。

### 方式一：ReShade 插件（推荐主力方案，支持 D3D11 / D3D12）

完整安装、超分接入、外观与多遍参数及 `ReShade.ini` 键值说明见 [ReShade 插件与安装指南](docs/ReShade.md) 与 [D3D12 超分适配器指南](docs/UpscaleAdapters.md)。

- **使用发行包图形化安装器**：退出游戏，完整解压发行 ZIP，运行 `Volta-Setup.exe`，选择实际渲染画面的游戏 EXE（标准包需同时选择自备 Small 权重或模型包；离线一键包自带模型与运行库），保持「自动检测」并点击「安装」。检测到兼容的 DLSS、原生 FSR 或原生 XeSS 时会在预览中列出；如需调整原版超分 DLL，会先展示路径与备份目录并逐次征得确认。
- **从源码仓库部署**：在仓库根目录先预览变更，再正式执行：

```powershell
.\tools\venv\Scripts\python.exe tools/install_reshade.py "D:\Games\Example\Game.exe" --dry-run
.\tools\venv\Scripts\python.exe tools/install_reshade.py "D:\Games\Example\Game.exe"
```

进入游戏后按 `Home` 打开 **Volta DLSS 5** 标签页，可实时切换视图（NR / 原始 / 分屏）、推理分辨率、接入方式与执行位置（超分前 / 超分后 / 滤镜前 / 滤镜后 / 自定义位置），并精细调节 NR 强度、风格、局部色调、结构、NR 皮肤、NR 多遍处理（1–4 遍）、编辑强度、多遍增量与 HDR 基准白。

### 方式二：非侵入式注入加载器（不改动游戏目录，D3D12）

编译产物默认位于 `build/native/`，模型包默认查找同目录或 `build/packs/vdlss_small.pack`。

**1. 使用 `voltanr_hook.dll`（轻量 Hook + OSD）**

```powershell
# 预设游戏（DIRECT 模式，管理员提权等待官方启动器拉起游戏并实时输出日志）
.\build\native\dlss5.exe --elevate --game sp --size 1280x720 --stats --timeout 300 --follow
.\build\native\dlss5.exe --elevate --game nte --size 1280x720 --stats --timeout 300 --follow

# 任意 D3D12 单机游戏：HOOK 模式支持启动前预挂或运行中热挂载（无需重启游戏）
.\build\native\dlss5.exe --mode hook --target YourGame.exe --size 1280x720 --stats --follow

# 进程初创时直接注入
.\build\native\dlss5.exe --mode direct --delay 500 --target YourGame.exe --size 1280x720 --stats --follow
```

**2. 外部注入 ReShade 与 `volta-dlss5.addon64`（零游戏目录改动 + 完整 ReShade 面板）**

将 `ReShade64.dll` 重命名为 `ReShade64.asi`，与 `volta-dlss5.addon64`、`vdlss_small.pack`、`ReShade.ini` 放在游戏目录之外的独立文件夹中，使用 `--reshade` 在游戏启动时直接注入：

```powershell
.\build\native\dlss5.exe --elevate --game sp --reshade "D:\Volta-Data\ReShade64.asi" --timeout 300
```

> 仓库也提供针对《白银之城》与《异环》的图形化外部注入打包脚本（[`tools/package_inject_packs.py`](tools/package_inject_packs.py)），详见[构建与打包](#3-构建图形化安装器与发行压缩包)。

**3. 配合第三方注入器直接加载 `voltanr_hook.dll`**

`voltanr_hook.dll` 可脱离 `dlss5.exe` 被外部注入器（如 XXMI-Launcher Extra Libraries）直接加载，在同目录放置可选的 `voltanr_hook.ini` 覆盖配置：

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

### 方式三：外部桌面捕获覆盖层（零进程注入）

仅在不希望向游戏进程加载任何模块时使用（要求游戏运行在无边框窗口、SDR 输出）：

```powershell
.\build\native\voltanr.exe --elevate --size 1280x720 --smooth --stats
```

`scripts/` 目录下同时提供了三个快捷批处理预设（`Start_DLSS5_*.bat`）。

---

## 命令行参数与热键

### `dlss5.exe` 主要选项

| 参数 | 说明 |
| :--- | :--- |
| `--game nte\|sp` | 内置预设（`nte`：`HTGame.exe`；`sp`：`SilverPalaceClient-Win64-Shipping.exe`，默认 `DIRECT` + `500 ms` 延迟） |
| `--target <name.exe>` | 目标进程名（可重复指定） |
| `--mode hook\|direct` | 注入模式：`hook`（`SetWindowsHookExW`，默认）或 `direct`（`CreateRemoteThread`） |
| `--launch <path\|auto>` | 由加载器直接拉起游戏（省略则等待手动或官方启动器拉起） |
| `--shell` / `--suspended` / `--parent <exe>` | 使用 `ShellExecuteW` 启动 / 挂起进程并提前注入 / 伪装父进程启动 |
| `--delay <ms>` | 注入后等待毫秒数再安装 D3D12 VTable Hook（默认 `0`） |
| `--timeout <s>` | 等待目标进程出现或注入完成的最大秒数（默认 `60`） |
| `--elevate` / `--no-window` | 通过 UAC 自动提权运行并镜像日志；`--no-window` 隐藏提权子进程窗口 |
| `--follow` / `--no-wait-ready` | 注入后持续跟踪日志 / 注入完成后立即退出不等待引擎就绪 |
| `--dll <path>` | 指定 `voltanr_hook.dll` 路径（默认同目录） |
| `--reshade <path>` | 改用 `DIRECT` 模式直接注入外部 ReShade 模块（须命名为如 `ReShade64.asi`，不可为 `dxgi.dll` / `d3d12.dll` / `ReShade64.dll`） |
| `--pack <file>` / `--log <file>` | 模型包路径 / 日志输出路径 |
| `--size <WxH>` / `--max-height <n>` | 锁定内部推理分辨率，或指定自动选择时的高度上限（默认 `1080`） |
| `--style <name\|val>` | 渲染风格：`standard`（默认）、`natural`、`cinematic` 或原始归一化浮点值 |
| `--tone <v>` / `--structure <v>` / `--intensity <v>` | 局部色调 / 结构强度 / 整体混合强度（默认 `1.0`） |
| `--temporal zero\|off` | 时序历史模式：`zero`（零运动历史，默认）或 `off`（逐帧独立） |
| `--reuse <n>` | 每次全网推理后复用 Delta 的帧数（`0` = 1/1，默认；`1` = 1/2；`2` = 1/3） |
| `--hdr auto\|hdr10` / `--hdr-white <nits>` | HDR 判定模式（`hdr10` 强制将 10-bit 后台缓冲视为 HDR10）与基准白亮度（默认 `203`） |
| `--split` / `--stats` / `--start-disabled` / `--fixed-noise` / `--spin` | 启动分屏 / 显示 OSD / 初始关闭 / 固定噪声 / CUDA 自旋调度 |
| `--dump <dir>` / `--dump-frame <n>` | 诊断帧导出目录与自动导出帧号 |

### 游戏内快捷键

所有快捷键在游戏窗口位于前台时生效，统一使用 **`Ctrl + Alt + 功能键`**：

| 快捷键 | 功能 | ReShade 插件 | `voltanr_hook.dll` | `voltanr.exe` |
| :--- | :--- | :---: | :---: | :---: |
| `Ctrl+Alt+F10` | 开关 DLSS 5（关闭时零 GPU 推理开销） | 支持 | 支持 | 支持 |
| `Ctrl+Alt+F11` | 分屏对比（左原画 / 右 DLSS 5） | 支持 | 支持 | 支持 |
| `Ctrl+Alt+F7` | 性能统计 OSD 开关 | 支持 | 支持 | 支持 |
| `Ctrl+Alt+F6` | 导出诊断帧（原图、结果、工作输入与 `delta.r10`） | 支持 | 支持 | 支持 |
| `Ctrl+Alt+F8` | 循环切换内部推理分辨率 | 面板切换 | 支持 | 支持 |
| `Ctrl+Alt+F4` | 循环切换风格（Standard / Natural / Cinematic） | 面板切换 | 支持 | 支持 |
| `Ctrl+Alt+F5` | 循环切换复用周期（`1/1` → `1/2` → `1/3`；`voltanr.exe` 为 Smooth / Exact） | 面板切换 | 支持 | 支持 |
| `Ctrl+Alt+F9` | 退出外部覆盖层 | — | — | 支持 |

ReShade 插件的快捷键在 ReShade 界面打开时同样有效，诊断帧默认输出至插件旁的 `volta-dlss5-dump\frameNNN`；`voltanr_hook.dll` 默认输出至 `dump12_hook\frameNNN`。

---

## 从源码构建、打包与回归测试

> 本仓库仅包含项目源代码，不提交专有模型权重、第三方工具链压缩包与编译产物（见 [`.gitignore`](.gitignore)）。本地完整构建需准备：
> - `tools/llvm-mingw/`（Clang/MinGW-w64 x64 工具链）
> - `tools/cuda/root/`（CUDA 12.4 头文件与 `ptxas`）
> - `tools/venv/`（Python 虚拟环境，含 PyTorch、CuPy、NumPy、`safetensors`）
> - `models/weights/dlssnr-small-weights-logical.safetensors`（用户自备的 Small 31-block 逻辑权重）

### 1. 编译原生 C++ 目标

```powershell
# 下载并按 SHA-256 校验 ReShade 6.8.0 与 Dear ImGui 1.92.5 头文件及测试用 ReShade64.dll
.\tools\venv\Scripts\python.exe .\tools\fetch_reshade_sdk.py

# 编译全部原生目标（也可按需传入单个或多个目标名）
.\tools\venv\Scripts\python.exe .\tools\build_native.py
```

`build_native.py` 默认生成全部二进制至 `build/native/`，包括：
- **核心与加载器**：`vdcli.exe`、`voltanr.exe`、`dlss5.exe`、`voltanr_hook.dll`
- **ReShade 插件与模型工具**：`volta-dlss5.addon64`（同时复制 `VoltaDLSS5.fx`）、`volta-trace.addon64`（诊断版）、`model_tool.exe`
- **D3D12 超分适配器**：`volta_fsr.dll`、`volta_native_ffx.dll`、`volta_xess_provider.dll`、`volta_native_xess.dll`、`volta_xess.dll`、`volta_ngx.dll`、`volta_fsr2.dll`、`volta_fsr3.dll`
- **测试宿主与单元测试**：`fakegame.exe`、`fakegame11.exe`、`fakegame12.exe`、`volta-test-capture.addon64`、`test_fsr_backend.dll`、`test_ngx_backend.dll`、`test_nr_look.exe`、`test_nr_scheduler.exe`、`test_scene_apply.exe`、`test_temporal_stability.exe`

> 缺少 `tools/reshade-sdk` 时，`build_native.py` 会自动跳过 `addon`、`addon_trace` 与 `addon_capture`。编译 `addon`、`addon_trace` 与 `test_nr_look` 会通过 NVRTC + `ptxas` 将 `kernels/frame.cu` 的 `sm_70` 外观增强模块内嵌进二进制；运行编译后的程序无需上述编译工具链。

### 2. GEMM 调优、模型包导出与无权重模板生成

```powershell
# 可选：针对当前 GPU 重新调优 GEMM 配置并更新 vdlss/gemm_tuning.json
.\tools\venv\Scripts\python.exe .\tools\tune_gemm.py small 1920x1080 1600x900 1280x720 960x540 640x360

# 导出单文件 Volta 模型包 -> build/packs/vdlss_small.pack
.\tools\venv\Scripts\python.exe .\vdlss\export.py small 1920x1080 1600x900 1280x720 960x540 640x360

# 仅刷新已有模型包中的 shared.cu 模块（HDR / 运动 / 深度内核），保持权重与网络计划不变
.\tools\venv\Scripts\python.exe -m vdlss.export small --refresh-shared

# 从参考模型包、逻辑权重与 build/ptx/*.cubin 生成不含权重的本地转换模板 -> build/native/vdlss_small.vdt
.\tools\venv\Scripts\python.exe .\tools\model_template.py
```

**关于网络对齐尺寸（[`frame.py`](vdlss/frame.py)）**：
- `network_extent` 将帧宽高各向上取整到 64 的倍数；若两者同时为 256 的倍数，宽度再加 64（因此 `1280×720` 运行在 `1344×768`），确保全局注意力 1/64 网格中保留填充 token。
- 对 `1920×1080` 与 `1600×900`，默认网络尺寸为 `1920×1088` 与 `1600×960`。导出时加 `--vendor-extent` 可切换为 128 对齐（`1920×1152`、`1600×1024`，面积增加约 6%，V100 耗时分别约 16.5 ms / 12.7 ms）。
- 导出命令接受任意分辨率；`1600×896`、`1280×704`、`1152×640`、`1024×576` 等本身为 64 倍数的尺寸无需镜像补齐，对应 GEMM 调优结果已包含在 [`gemm_tuning.json`](vdlss/gemm_tuning.json) 中。

### 3. 构建图形化安装器与发行压缩包

```powershell
# 使用带 Tcl/Tk 的 Windows x64 Python 3.12 准备打包虚拟环境
.\tools\venv\Scripts\python.exe -m venv .\build\setup-venv
.\build\setup-venv\Scripts\python.exe -m pip install pyinstaller==6.22.3 py7zr==1.1.4 pefile==2024.8.26

# 构建 Volta-Setup.exe 与标准发行包 build/Volta-DLSS5-ReShade.zip（不含模型权重和第三方游戏运行库）
.\tools\venv\Scripts\python.exe .\tools\package_addon.py
```

本地自用离线包（不随源码仓库分发）：
- 加 `--one-click`（需本机准备 `build/packs/vdlss_small.pack` 与 `build/optiscaler-pinned/`）：额外生成 `build/Volta-DLSS5-ReShade-OneClick.zip`。
- 加 `--inject-one-click`（或直接运行 `tools/package_inject_packs.py`）：额外生成面向《白银之城》与《异环》的独立 GUI 外部注入离线包（`Volta-DLSS5-SilverPalace-OneClick.zip`、`Volta-DLSS5-NTE-OneClick.zip`）。

### 4. 自动化测试与回归套件

```powershell
# 1. Python Volta 引擎精度与多帧管线校验（对比官方参考输出）
.\tools\venv\Scripts\python.exe .\tools\test_engine.py small 640x360
.\tools\venv\Scripts\python.exe .\tools\test_frame.py small 640x360 4

# 2. C++ Native 运行时与 Python 逐像素一致性及外观多遍校验
.\tools\venv\Scripts\python.exe .\tools\test_native.py small 1920x1080
.\build\native\test_nr_look.exe .\build\packs\vdlss_small.pack
.\build\native\test_temporal_stability.exe .\build\packs\vdlss_small.pack

# 3. D3D12↔CUDA 零拷贝桥接（含 SDR / HDR10 / scRGB / 分屏）
.\tools\venv\Scripts\python.exe .\tools\test_bridge.py

# 4. voltanr_hook.dll PE 依赖检查 + HOOK / DIRECT / 热挂载 / 挂起注入回归
.\tools\venv\Scripts\python.exe .\tools\test_hook.py

# 5. ReShade 插件全套回归（D3D11 & D3D12；去掉 --no-hotkeys 可同时测试前景热键）
.\tools\venv\Scripts\python.exe .\tools\test_addon.py --api 11 --no-hotkeys
.\tools\venv\Scripts\python.exe .\tools\test_addon.py --api 12 --no-hotkeys
.\tools\venv\Scripts\python.exe .\tools\test_addon.py --look-only --screenshots .\build\native\ui_check

# 6. 运动场、深度重投影、间歇提交与 FFX 模拟后端
.\tools\venv\Scripts\python.exe .\tools\test_motion.py
.\tools\venv\Scripts\python.exe .\tools\test_fsr.py
.\tools\venv\Scripts\python.exe .\tools\test_intermittent.py
.\build\native\test_nr_scheduler.exe
.\build\native\test_scene_apply.exe

# 7. 超分适配器 ABI、原生 XeSS 导出表与模型生成器测试
.\tools\venv\Scripts\python.exe .\tools\test_upscale_adapters.py
.\tools\venv\Scripts\python.exe .\tools\test_model_tool.py
.\build\setup-venv\Scripts\python.exe .\tools\test_native_xess.py

# 8. 真实第三方 D3D12 超分库端到端验证（传入本机可信 DLL 的绝对路径）
.\tools\venv\Scripts\python.exe .\tools\test_fsr_real.py "C:\path\to\amd_fidelityfx_dx12.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py "C:\path\to\amd_fidelityfx_dx12.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py --xess "C:\path\to\libxess.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py --ngx "C:\path\to\amd_fidelityfx_dx12.dll"
.\tools\venv\Scripts\python.exe .\tools\test_scene.py --ngx --xess "C:\path\to\libxess.dll"

# 9. 安装器、下载校验、离线包与外部注入包回归（需先构建对应发行包）
.\build\setup-venv\Scripts\python.exe -m unittest discover -s tools -p "test_install*.py"
.\build\setup-venv\Scripts\python.exe -m unittest .\tools\test_inject_packs.py
```

**诊断帧与帧追踪分析**：
- 游戏内按 `Ctrl+Alt+F6` 导出的诊断帧可用 `.\tools\venv\Scripts\python.exe .\tools\check_shared_dump.py <dump_dir>` 校验合成误差并输出 PNG。启用运动矢量时还会额外写入 `motion.f32`（每像素 2 个 float32 累计 UV 偏移，无效位置记为 `(2, 2)`）。
- 诊断版插件 `volta-trace.addon64`（不随发行包分发）支持在 `ReShade.ini` 的 `[VOLTA-DLSS5]` 中配置 `TraceFrames`（上限 `60000`）与 `TracePixels=1`，输出记录至 `DumpDir`，可用 `tools/analyze_frame_trace.py <DumpDir> --group segment` 分段分析。

---

## 目录结构

```text
Volta-DLSS5/
├── docs/                        # 专题使用与技术文档
│   ├── ReShade.md               # ReShade 插件、图形化安装器与外观调节指南
│   ├── UpscaleAdapters.md       # D3D12 超分适配器与 OptiScaler 集成指南
│   └── ModelTool.md             # 本地无 Python Small 模型包构建指南
├── kernels/                     # Volta sm_70 手写 CUDA 内核
│   ├── common.cuh               # FP16x2 Softmax / E4M3 / 门控激活辅助函数
│   ├── gemm16.cu                # wmma m16n16k16 分块预取 GEMM + Split-K 归约
│   ├── gemm.cu                  # wmma m32n8k16 预打包权重 GEMM
│   ├── win32.cu                 # 融合 32-token 窗口注意力 + 流式 FFN
│   ├── ffn.cu                   # 协作共享内存 branch_expand 与 split_group
│   ├── attn.cu                  # 窗口注意力、全局注意力与合并访存 gkv_prep
│   ├── frame.cu                 # 帧前后处理、时序特征拼接、噪声与多遍外观控制
│   ├── resample.cu              # 图像缩放算子
│   └── shared.cu                # 显存零拷贝降采样 / HDR 映射 / 运动深度重投影 / Delta 合成 / OSD
├── vdlss/                       # Python 引擎、PTX 编译、GEMM 调优与模型打包器
│   ├── engine.py                # 31-block 网络执行图与显存池规划
│   ├── export.py                # 导出单文件 .pack（cubin + 权重 + 多分辨率执行计划）
│   ├── pack.py                  # Volta WMMA Operand-B 权重重排
│   ├── tune.py                  # CUDA Graph 内 GEMM 实测调优器
│   ├── gemm_tuning.json         # Tesla V100 调优结果表
│   ├── build.py / cuenv.py      # NVRTC + ptxas 编译与本地 CUDA 环境定位
│   └── frame.py / refcap.py     # 帧管线与官方参考捕获
├── native/                      # 零依赖 C++ 运行时、插件、适配器、加载器与测试宿主
│   ├── vdlss.h / vdlss.cpp      # CUDA Driver API + CUDA Graph 推理运行时
│   ├── cuda_api.h / .cpp        # nvcuda.dll 动态加载封装
│   ├── d3d12_bridge.h / .cpp    # D3D12 共享堆 / 共享围栏零拷贝桥接与看门狗
│   ├── d3d11_bridge.h / .cpp    # D3D11 共享纹理与 D3D12 跨接口桥接
│   ├── addon.cpp / VoltaDLSS5.fx# volta-dlss5.addon64（ReShade 插件、面板与空标记滤镜）
│   ├── nr_session.h / .cpp      # 与接入方式无关的会话层（后台加载、交换链管理、状态汇报）
│   ├── nr_scheduler.h / .cpp    # D3D12 超分调度、队列校验与单帧场景历史管理
│   ├── scene_apply.h / .cpp     # D3D12 计算着色器增量重投影与深度遮挡拒绝
│   ├── motion_feed.h / .cpp     # D3D12 运动矢量与深度快照及命令提交跟踪
│   ├── volta_*.cpp              # FFX / 原生 FSR / 原生 XeSS / XeSS Provider / NGX / FSR2 / FSR3 适配器
│   ├── hook.cpp / loader.cpp    # voltanr_hook.dll 与 dlss5.exe（HOOK / DIRECT / --reshade）
│   ├── hook_ipc.h               # 跨完整性级别共享内存与事件 IPC
│   ├── model_tool.cpp           # 独立 CPU Small 模型包生成器
│   ├── reshade_shim.h           # ReShade / ImGui 头文件入口与 MSVC↔MinGW ABI 约束
│   ├── voltanr.cpp / vdcli.cpp  # 零注入桌面捕获覆盖层主机与离线压测 CLI
│   └── fakegame*.cpp / test_*   # D3D11 / D3D12 回归宿主与原生单元测试
├── tools/                       # 构建、安装器、打包与自动化测试脚本
│   ├── build_native.py          # 原生 C++ 目标与内嵌外观内核构建脚本
│   ├── fetch_reshade_sdk.py     # ReShade / Dear ImGui SDK 下载与 SHA-256 校验
│   ├── model_template.py        # 无权重模板 vdlss_small.vdt 生成器
│   ├── install_reshade.py       # ReShade 与超分适配器命令行部署/检查/修复/卸载核心
│   ├── build_installer.py / installer_*.py       # Volta-Setup.exe 图形化安装器
│   ├── build_inject_launchers.py / inject_*.py   # 独立 DX12 外部注入启动器
│   ├── package_addon.py / package_inject_packs.py# 发行压缩包与离线包构建脚本
│   └── test_*.py / check_*.py / analyze_*.py     # 精度、桥接、插件、超分与安装器自动化测试
└── scripts/
    ├── setup_v100_gpu.ps1       # 配置 Windows 高性能 GPU 首选项（锁定 V100）
    └── Start_DLSS5_*.bat        # 外部覆盖层主机 voltanr.exe 的快捷启动预设
```

---

## 已知限制与故障排查

- **显卡不匹配（日志提示 `ignoring swapchain on non-CUDA adapter` 或面板显示「游戏在另一块显卡上」）**：说明游戏未在 Volta GPU 上渲染。请在 Windows「设置 → 系统 → 屏幕 → 显示卡」中将游戏主程序设为高性能 GPU（Tesla V100）后重启游戏。
- **HDR 画面异常**：HDR10 要求交换链正确声明 PQ / BT.2020，scRGB 使用 `RGBA16F`，不支持 HLG。若亮度或色彩异常，请确认面板识别的色彩空间与游戏内的 Paper White 数值一致。
- **`DIRECT` 注入报错 `VirtualAllocEx failed (error 5)`**：部分受 DRM 或进程缓解策略保护的游戏会在启动初期拒绝跨进程内存分配，改用 `--mode hook`（支持启动前预挂与运行中热挂载）或使用 ReShade 插件即可。
- **时序与复用滞后**：D3D11、`dlss5.exe` Hook 及无兼容运动源的 D3D12 场景使用零运动历史；Present 复用（`1/2`、`1/3`）在快速转动镜头时可能产生轻微滞后，切回每帧运行即可消除。
- **WDDM 下的耗时读数**：部分游戏或复用模式下，WDDM 会交替调度 D3D12 渲染与 CUDA 推理，导致 OSD 中的 `ms` 读数包含穿插进来的渲染时间片（纯网络耗时不变，实际帧率通常更高）。
- **接口与功能范围**：支持 Windows x64 下的 D3D11 与 D3D12；暂不支持 Vulkan、HLG、多重采样 D3D11 后台缓冲或与游戏帧生成同步使用（开启帧生成可能导致超分场景与运动矢量无法稳定匹配，建议关闭帧生成以启用超分前/后场景模式）。

---

## 免责声明与许可证

- **免责声明**：本项目的进程内接入组件（`volta-dlss5.addon64`、`dlss5.exe`、`voltanr_hook.dll` 及各超分适配器）仅供技术研究与允许加载模组的本地单机环境使用。在启用反作弊的联网游戏中使用 DLL 注入或无签名 ReShade 插件均存在被拦截或账号风控的风险，请自行评估并承担责任。本仓库不包含任何 NVIDIA 专有二进制或模型权重文件。
- **许可证**：本仓库源代码以 [MIT 许可证](LICENSE) 发布。
