# Volta-DLSS5

在 **NVIDIA Volta (`sm_70` / Tesla V100)** 架构上原生运行 **DLSS 5（Neural Rendering, `nvngx_dlssnr.dll` 310.9.16 Small 31-block）** 的独立 CUDA 推理引擎与零拷贝 D3D12 游戏集成框架。

- **原生 Volta `sm_70` 内核**：手写 WMMA（`m16n16k16` / `m32n8k16`）分块矩阵乘、融合窗口注意力与 FP16x2 向量化算子，结合 CUDA Graph 静态捕获，在 V100 上实现 **4.1–14.8 ms** 级全网推理（对比官方参考输出 **PSNR 48.4 dB**）。
- **零拷贝 D3D12↔CUDA 桥接**：通过 D3D12 共享提交堆与共享围栏（`ID3D12Fence`）直接在显存内完成降采样、神经渲染、Delta 合成与 OSD 绘制，全程不经过 PCIe 回读。
- **非侵入式注入加载器**：参考 XXMI-Launcher 架构实现 `dlss5.exe` + `voltanr_hook.dll`，支持 `DIRECT`（进程创建注入）与 `HOOK`（`WH_CBT` / 定点 `WH_GETMESSAGE` 热挂载）双模式，**不修改游戏目录任何文件**。
- **4K 实机验证通过**：已在《白银之城》、《异环》与《最后的生还者 第一部》三款 D3D12 游戏中完成 4K（`3840x2160`）长时实机验证。

---

## 目录

- [背景与架构](#背景与架构)
- [核心技术实现](#核心技术实现)
- [性能与精度基准](#性能与精度基准)
- [快速上手](#快速上手)
- [命令行参数与热键](#命令行参数与热键)
- [从源码构建与回归测试](#从源码构建与回归测试)
- [目录结构](#目录结构)
- [已知限制与故障排查](#已知限制与故障排查)

---

## 背景与架构

### 为什么需要独立的 Volta 引擎？

1. **硬件指令不兼容**：社区针对 RTX 30/40 系的 `nvngx_dlssnr.dll` PTX 补丁依赖 Ampere (`sm_80/86`) 的 `mma.sync.aligned.m16n8k16` 与 `cp.async` 指令，Volta (`sm_70`) 硬件仅支持 `wmma` 且无原生 FP8 单元，无法直接复用。
2. **游戏端未集成接口**：绝大多数现有游戏并未原生调用 NGX Feature 18（Neural Rendering），需要通过 D3D12 SwapChain 拦截在呈现前插入神经渲染后处理管线。

### 系统管线总览

```mermaid
flowchart LR
    subgraph Offline["离线构建阶段 (Python + CUDA 12.4 ptxas)"]
        W["官方权重<br/>safetensors"] --> P["Volta Fragment 打包<br/>+ GEMM 自动调优"]
        K["sm_70 CUDA 内核<br/>src/kernels/*.cu"] --> P
        P --> PACK["单文件模型包<br/>vdlss_small.pack (252 MiB)"]
    end

    subgraph Runtime["游戏运行时 (主方案: 零拷贝进程内 D3D12 Hook)"]
        L["dlss5.exe<br/>DIRECT / HOOK 注入"] -.-> H["voltanr_hook.dll<br/>COM VTable Hook"]
        G["D3D12 游戏帧<br/>Present / Present1"] --> H
        H --> B["D3D12Bridge<br/>共享显存 + ID3D12Fence"]
        PACK --> E["vdlss 运行时<br/>CUDA Graph (sm_70)"]
        B <-->|"显存零拷贝 + 异步围栏同步"| E
        B --> OUT["原位写回 Backbuffer<br/>+ CUDA OSD 叠加"]
    end
```

项目同时保留了独立外部覆盖层主机 [`voltanr.exe`](src/native/voltanr.cpp)（基于 DXGI Desktop Duplication 与 `WDA_EXCLUDEFROMCAPTURE`），作为无法或不希望进行进程内注入时的备选路径；日常性能优先场景一律以 `dlss5.exe` + `voltanr_hook.dll` 为主方案。

---

## 核心技术实现

### 1. Volta `sm_70` Tensor Core 内核簇（`src/kernels/`）

- **双 WMMA GEMM 路径**：
  - [`gemm16.cu`](src/kernels/gemm16.cu)：基于 `wmma m16n16k16` 的 CTA 共享内存分块 GEMM，带寄存器预取、无 Bank 冲突的 `16x24` `union` 写回缓冲、融合逐通道残差（`R * Dvec`）、门控激活、4-bit 舍入及 Split-K 归约（`gemm16_reduce`）。
  - [`gemm.cu`](src/kernels/gemm.cu)：基于 `wmma m32n8k16` 与离线预排布 Operand-B Fragment（[`pack.py`](src/vdlss/pack.py)）的寄存器分块内核，负责 `gemm16` 跑不了的窄矩阵，在深层 token 数较少的层上也常比 `gemm16` 快。
  - 每种全连接层形状用哪个内核、哪种分块，由 [`tune.py`](src/vdlss/tune.py) 实测决定并固化到 [`gemm_tuning.json`](src/vdlss/gemm_tuning.json)。候选方案放进 CUDA Graph 里、用设备侧事件计时，与运行时执行计划的方式一致。
- **融合注意力与 FFN**：
  - [`win32.cu`](src/kernels/win32.cu)：32-token 局部窗口自注意力与流式 FFN 融合，单次 `__syncthreads()` 复用 8 KB 共享内存，寄存器压至 95–96 个（0 溢出）。
  - [`ffn.cu`](src/kernels/ffn.cu)：多 Warp 协作共享内存加载与 32 通道分块流式计算（`branch_expand` / `split_group`），消除大分组下的局部内存溢出。
  - [`attn.cu`](src/kernels/attn.cu) & [`common.cuh`](src/kernels/common.cuh)：4 路交错窗口/全局注意力、合并访存 `gkv_prep`，以及基于 Volta 原生 `HSET2/HADD2/HFMA2/HMUL2` 的位精确 FP16x2 Softmax 与 E4M3 量化辅助函数。
- **共享缓冲前后处理**（[`shared.cu`](src/kernels/shared.cu)）：直接在 V100 显存内对 D3D12 后台缓冲执行盒滤降采样、Delta 双线性上采样合成、分屏白线与 OSD 混合，原生支持 `BGRA8`、`RGBA8` 及 `R10G10B10A2` 格式。

### 2. 零依赖 C++ 推理运行时（`src/native/vdlss.cpp`）

- 仅通过 `LoadLibraryW("nvcuda.dll")` 动态解析 CUDA Driver API（[`cuda_api.h`](src/native/cuda_api.h)），运行时无需安装 CUDA Toolkit。
- 切换分辨率计划（`vd_select`）时自动将 31-block 网络的 160+ 个内核捕获为 **CUDA Graph**（`cuStreamBeginCapture_v2` → `cuGraphLaunch`），消除每帧 CPU 启动开销。
- 通过 `cuImportExternalMemory` / `cuImportExternalSemaphore` 实现 D3D12 与 CUDA 的纯 GPU 侧同步，配合看门狗线程（[`d3d12_bridge.cpp`](src/native/d3d12_bridge.cpp)）防止异常情况下队列死锁。

### 3. XXMI 风格注入器与 D3D12 Hook（`src/native/loader.cpp`、`hook.cpp`）

- **纯 COM VTable Hook**：不对 `dxgi.dll` / `D3D12Core.dll` 做 `.text` 代码段修改或 RWX 跳板，兼容 D3D12 Agility SDK，且可干净地挂载在 NVIDIA Streamline（`sl.interposer.dll`）下方。
- **零静态图形依赖**：`voltanr_hook.dll` 不静态链接 `d3d12.dll`、`dxgi.dll` 或 `nvcuda.dll`；在全局 `WH_CBT` 钩子期间短暂进入非目标桌面进程时不做任何加载和初始化，直接返回。
- **三级 CommandQueue 解析**：优先从 `CreateSwapChain*`（Tier 1）与 `ResizeBuffers1`（Tier 2）精确捕获呈现队列，对已启动游戏热挂载时自动回退至同设备 `ExecuteCommandLists` 观测（Tier 3）。
- **跨完整性级别 IPC**：通过 `Local\VoltaNRHookConfig` 与自定义 SDDL 安全描述符（[`hook_ipc.h`](src/native/hook_ipc.h)），支持管理员权限加载器与普通/管理员权限游戏进程无缝通信，并可将提权后的日志实时镜像回终端。

---

## 性能与精度基准

**测试平台**：NVIDIA Tesla V100-SXM2-32GB（1530 MHz / 300 W，WDDM，Driver 582.99）｜ 输出分辨率 `3840x2160`（4K）

### 1. 纯 CUDA 推理耗时与精度（`vdcli.exe`，含 HtoD + 完整 31-block 网络 + DtoH）

| 内部推理分辨率 | 优化前中位耗时 | 优化后中位耗时 | 吞吐提升 | 理论推理上限 |
| :--- | :---: | :---: | :---: | :---: |
| `640x360` | 5.95 ms | **4.95 ms** | +20% | ~202 fps |
| `960x540` | 8.79 ms | **6.61 ms** | +33% | ~151 fps |
| `1280x720` | 11.99 ms | **8.81 ms** | **+36%** | ~113 fps |
| `1600x900` | 16.76 ms | **12.96 ms** | **+29%** | ~77 fps |
| `1920x1080` | 21.98 ms | **16.83 ms** | **+31%** | ~59 fps |

- **数值精度**（`test_engine.py small 640x360`，对比 NVIDIA 官方参考输出）：**PSNR = 48.4 dB**，效果相关性 **0.9966**。
- **Native 一致性**（`test_native.py small 1280x720` / `1920x1080`）：C++ 运行时与 Python 引擎逐像素 **100.00% 完全一致（最大误差 0/255）**。

### 2. D3D12 零拷贝桥接吞吐（`fakegame12.exe` + `voltanr_hook.dll`）

| 后台缓冲规格 | 推理分辨率 | 纯网络耗时 | 实测帧率 | 像素一致性 |
| :--- | :---: | :---: | :---: | :---: |
| `1920x1080` (`RGBA8`) | `640x360` | 3.99 ms | **223.5 fps** | 100.0000% |
| `1920x1080` (`RGB10A2`) | `960x540` | 5.64 ms | **164.5 fps** | 100.0000% |
| `1920x1080` (`RGB10A2`) | `1280x720` | 7.78 ms | **122.0 fps** | 100.0000% |
| `3840x2160` (`BGRA8`) | `1600x900` | — | **73.6 fps** | 100.0000% |
| `3840x2160` (`RGB10A2`) | `1920x1080` | — | **58.0 fps** | 100.0000% |

### 3. 4K 游戏实机验证结果（`3840x2160`, `DXGI_FORMAT_R10G10B10A2_UNORM`）

| 游戏 | 进程名 | 注入方式 | 连续验证时长 | 4K 实机帧率与纯网络耗时 |
| :--- | :--- | :--- | :---: | :--- |
| **《白银之城》**（Silver Palace） | `SilverPalaceClient-Win64-Shipping.exe` | `--game sp`（`DIRECT`） | 13m 38s | `640x360`: 4.1 ms / **52–61 fps**<br/>`1280x720`: 8.0 ms / **40–52 fps**（`reuse 1/2–1/3`: **48–64.5 fps**）<br/>`1920x1080`: 14.8 ms / **33.5–47 fps** |
| **《异环》**（NTE） | `HTGame.exe` | `--game nte`（`DIRECT`） | 17m 52s | `960x540`: 5.9 ms<br/>`1280x720`: 8.0 ms / **30–47 fps**<br/>`1600x900`: 11.7 ms / **36–37 fps**（`reuse 1/2`）<br/>`1920x1080`: 14.8 ms / **34.5–37.5 fps**（`reuse 1/2–1/3`） |
| **《最后的生还者 第一部》**（TLOU Part I） | `tlou-i.exe` | `--mode hook`（定点 `WH_GETMESSAGE` 热挂载） | 13m 23s | `1280x720`: 8.0 ms / **42–46 fps**<br/>`1600x900`: 11.7 ms / **35–38 fps**<br/>`1920x1080`: 14.8 ms / **28–32 fps** |

---

## 快速上手

### 前置条件

1. **硬件与系统**：Windows 10/11 x64，NVIDIA Volta (`sm_70`) GPU（Tesla V100 等）及最新官方驱动。
2. **游戏渲染卡选择**：如果 V100 为无视频输出的计算卡（通过核显/副卡显示），请确保目标游戏在 Windows「设置 → 系统 → 屏幕 → 显示卡」中设为**高性能 GPU（Tesla V100）**；也可运行 [`scripts/setup_v100_gpu.ps1`](scripts/setup_v100_gpu.ps1) 一键配置（加 `-Undo` 可撤销）。
3. **关闭游戏内 HDR**：当前模型按 SDR sRGB 输入处理，请先在游戏图像设置中关闭 HDR。

### 常用启动示例

所有原生程序默认输出在 `build/native/`，模型包默认读取同目录或 `build/packs/vdlss_small.pack`。

**1. 预设游戏（管理员权限启动器，等待进程启动并自动注入）**

```powershell
# 白银之城（DIRECT 模式，500ms 延迟，1280x720，显示左上角 OSD 与实时日志）
.\build\native\dlss5.exe --elevate --game sp --size 1280x720 --stats --timeout 300 --follow

# 异环（DIRECT 模式，500ms 延迟）
.\build\native\dlss5.exe --elevate --game nte --size 1280x720 --stats --timeout 300 --follow
```

**2. 任意 D3D12 单机游戏（支持启动前预挂或游戏运行中热挂载）**

```powershell
# 推荐：HOOK 模式（游戏已运行时会自动使用定点 WH_GETMESSAGE 立即热挂载，无需重启游戏）
.\build\native\dlss5.exe --mode hook --target tlou-i.exe --size 1280x720 --stats --follow

# 若需在进程刚启动时直接注入
.\build\native\dlss5.exe --mode direct --delay 500 --target YourGame.exe --size 1280x720 --stats --follow
```

**3. 配合第三方注入器（独立加载 `voltanr_hook.dll`）**

`voltanr_hook.dll` 支持脱离 `dlss5.exe` 被外部注入器（例如 XXMI-Launcher Extra Libraries）直接加载，在同目录放置可选的 `voltanr_hook.ini` 即可覆盖参数：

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
```

**4. 备选外部覆盖层主机（零进程注入）**

仅在不能或不想注入目标进程时使用（要求游戏为无边框窗口）：

```powershell
.\build\native\voltanr.exe --elevate --size 1280x720 --smooth --stats
```

---

## 命令行参数与热键

### `dlss5.exe` 主要选项

| 参数 | 说明 |
| :--- | :--- |
| `--game nte\|sp` | 内置预设（`nte`: `HTGame.exe`；`sp`: `SilverPalaceClient-Win64-Shipping.exe`，默认 `DIRECT` + `500ms` 延迟） |
| `--target <name.exe>` | 目标进程名（可重复指定） |
| `--mode hook\|direct` | 注入模式：`hook`（`SetWindowsHookExW`，通用默认）或 `direct`（`CreateRemoteThread`） |
| `--launch <path\|auto>` | 由加载器直接拉起游戏（省略则为等待官方启动器手动启动模式） |
| `--delay <ms>` | 注入后等待毫秒数再安装 D3D12 VTable Hook |
| `--elevate` | 通过 UAC 自动提权运行，并将提权子进程日志与 Hook 日志镜像至当前终端 |
| `--timeout <s>` | 等待目标进程出现或注入完成的最大秒数（默认 `60`） |
| `--follow` | 注入后持续跟踪输出 `voltanr_hook.log` |
| `--size <WxH>` | 锁定内部推理分辨率（`1920x1080` / `1600x900` / `1280x720` / `960x540` / `640x360`） |
| `--max-height <n>` | 自动选择分辨率时的高度上限（默认 `1080`） |
| `--style <name\|val>` | 渲染风格：`standard`（默认）、`natural`、`cinematic` 或浮点值 |
| `--tone <v>` / `--structure <v>` | 局部色调 / 结构强度（默认 `1.0`） |
| `--intensity <v>` | 整体效果强度 `0..1`（默认 `1.0`） |
| `--temporal zero\|off` | 时序历史模式：`zero`（零光流历史，默认）或 `off`（逐帧独立） |
| `--reuse <n>` | 每完成 1 次全网推理后复用该 Delta 的后续帧数（`0` = 1/1，默认；`1` = 1/2；`2` = 1/3） |
| `--split` / `--stats` / `--start-disabled` | 启动时默认开启分屏对比 / 性能 OSD / 初始关闭状态 |
| `--dump <dir>` / `--dump-frame <n>` | 诊断帧导出目录与自动导出帧号 |

### 游戏内实时快捷键

所有热键均在游戏窗口位于前台时生效，组合键为 **`Ctrl + Alt + 功能键`**：

| 快捷键 | 功能 | 说明 |
| :--- | :--- | :--- |
| `Ctrl+Alt+F10` | 开关 DLSS 5 | 关闭时完全跳过 `D3D12Bridge`，零 GPU 开销 |
| `Ctrl+Alt+F11` | 分屏对比 | 左半屏原画 / 右半屏 DLSS 5（带白线分隔） |
| `Ctrl+Alt+F8` | 切换推理分辨率 | 热切换 `1920x1080` → `1600x900` → `1280x720` → `960x540` → `640x360` |
| `Ctrl+Alt+F4` | 切换风格 | 循环切换 `Standard` / `Natural` / `Cinematic` |
| `Ctrl+Alt+F5` | 切换 Delta 复用周期 | 循环切换 `1/1` → `1/2` → `1/3`（在 `voltanr.exe` 中为切换 Smooth / Exact） |
| `Ctrl+Alt+F7` | 性能 OSD 开关 | 左上角显示分辨率、帧率、网络耗时与复用倍率 |
| `Ctrl+Alt+F6` | 导出诊断帧 | 将原图、合成结果、降采样输入与 `delta.r10` 写入 `dump12_hook/frameNNN` |
| `Ctrl+Alt+F9` | 退出外部覆盖层 | 仅 `voltanr.exe` 使用 |

---

## 从源码构建与回归测试

> 本仓库不提交专有模型权重、第三方工具链压缩包与编译产物（见 [`.gitignore`](.gitignore)）。本地构建需准备 `llvm-mingw`（`tools/llvm-mingw`）、CUDA 12.4 `ptxas`（`tools/cuda/root`）、Python 虚拟环境（`tools/venv`，含 PyTorch / CuPy / NumPy）以及提取后的权重文件（`models/weights/dlssnr-small-weights-logical.safetensors`）。

### 1. 编译所有原生 C++ 目标

```powershell
# 编译 vdcli.exe, voltanr.exe, dlss5.exe, voltanr_hook.dll, fakegame.exe, fakegame12.exe
.\tools\venv\Scripts\python.exe .\src\tools\build_native.py
```

### 2. GEMM 自动调优与模型包导出

```powershell
# 可选：针对当前 GPU 重新调优 GEMM 配置并更新 src/vdlss/gemm_tuning.json
.\tools\venv\Scripts\python.exe .\src\tools\tune_gemm.py small 1920x1080 1600x900 1280x720 960x540 640x360

# 导出单文件 Volta 模型包 -> build/packs/vdlss_small.pack
.\tools\venv\Scripts\python.exe .\src\vdlss\export.py small 1920x1080 1600x900 1280x720 960x540 640x360
```

命令里的尺寸是帧尺寸，可以写任意尺寸；网络实际运行的尺寸由 [`frame.py`](src/vdlss/frame.py) 的 `network_extent` 决定：

- 每个方向向上取整到 64 的倍数；两个方向都恰好是 256 的倍数时，宽度再加 64。后一步是官方运行时的做法，`1280x720` 因此运行在 `1344x768` 而不是 `1280x768`。少了它，全局注意力的 1/64 网格里没有任何填充 token，而网络有几个注意力头的权重主要落在填充 token 上：同一张静止的游戏画面累积 8 帧历史后，`1280x768` 与 `1344x768` 的结果只剩约 33 dB。
- `1920x1080` 与 `1600x900` 在官方运行时里按 128 对齐（`1920x1152`、`1600x1024`），本项目默认仍用 `1920x1088`、`1600x960`。导出时加 `--vendor-extent` 可改成与官方完全一致，网络面积增加约 6%（V100 上 `1920x1080` 由 15.9 ms 变为 16.5 ms，`1600x900` 由 12.3 ms 变为 12.7 ms）。两种尺寸的结果差别很小：同一张静止的游戏画面累积 8 帧历史后，`1920x1080` 为 44 dB、`1600x900` 为 42 dB，整体亮度分别相差约 0.7/255 与 1.5/255。
- 本身就是 64 倍数的尺寸不需要镜像补齐，同样的耗时能处理更多真实像素，可以按需加进导出命令：`1600x896`（11.8 ms）、`1280x704`（7.8 ms）、`1152x640`（6.9 ms）、`1024x576`（5.9 ms）；默认五档依次为 15.9 / 12.3 / 8.5 / 5.7 / 3.7 ms（设备耗时中位数，含上传与回读）。其中只有 `1024x576` 是严格的 16:9，其余三个偏差 0.5%–2.3%，画面会被轻微拉伸后送入网络。这些尺寸的调优结果已在 [`gemm_tuning.json`](src/vdlss/gemm_tuning.json) 中。

### 3. 精度与端到端回归测试

```powershell
# 1. Python Volta 引擎 vs 官方参考精度验证（PSNR / 相关性）
.\tools\venv\Scripts\python.exe .\src\tools\test_engine.py small 640x360
.\tools\venv\Scripts\python.exe .\src\tools\test_frame.py small 640x360 4

# 2. C++ Native 运行时 vs Python 逐像素一致性校验（含 CUDA Graph）
.\tools\venv\Scripts\python.exe .\src\tools\test_native.py small 1920x1080

# 3. D3D12↔CUDA 零拷贝桥接 5 组格式/分辨率测试（BGRA8 / RGBA8 / RGB10A2 + 分屏）
.\tools\venv\Scripts\python.exe .\src\tools\test_bridge.py

# 4. voltanr_hook.dll PE 依赖卫生检查 + HOOK / DIRECT / 热挂载 / 挂起注入全套回归
.\tools\venv\Scripts\python.exe .\src\tools\test_hook.py

# 5. 将游戏内 F6 导出的诊断帧转存为 PNG 并校验误差
.\tools\venv\Scripts\python.exe .\src\tools\check_shared_dump.py .\build\native\dump12_hook\frame000
```

---

## 目录结构

```text
Volta-DLSS5/
├── src/
│   ├── kernels/                 # Volta sm_70 手写 CUDA 内核
│   │   ├── common.cuh           # FP16x2 向量化 Softmax / E4M3 / 门控激活辅助函数
│   │   ├── gemm16.cu            # wmma m16n16k16 分块预取 GEMM + Split-K 归约
│   │   ├── gemm.cu              # wmma m32n8k16 预打包权重 GEMM
│   │   ├── win32.cu             # 融合 32-token 窗口注意力 + 流式 FFN
│   │   ├── ffn.cu               # 协作共享内存 branch_expand 与 split_group
│   │   ├── attn.cu              # 窗口注意力、全局注意力与合并访存 gkv_prep
│   │   ├── frame.cu             # 帧前后处理、时序特征拼接与噪声生成
│   │   ├── resample.cu          # 图像缩放算子
│   │   └── shared.cu            # D3D12 共享显存零拷贝降采样 / Delta 合成 / OSD 叠加
│   ├── vdlss/                   # Python 引擎、内核编译缓存、调优器与打包器
│   │   ├── engine.py            # 31-block 网络执行图与内存规划
│   │   ├── export.py            # 导出独立 .pack（PTX + 权重 + 多分辨率执行计划）
│   │   ├── pack.py              # Volta WMMA Operand-B 权重重排
│   │   ├── tune.py              # GEMM 形状实测调优器
│   │   ├── gemm_tuning.json     # V100 调优结果缓存
│   │   ├── build.py / cuenv.py  # PTX 编译与本地 CUDA 环境定位
│   │   └── frame.py / refcap.py # 帧管线与官方参考捕获
│   ├── native/                  # 零依赖 C++ 运行时、注入器与测试宿主
│   │   ├── vdlss.h / vdlss.cpp  # CUDA Driver API + CUDA Graph 推理运行时
│   │   ├── cuda_api.h / .cpp    # nvcuda.dll 动态加载封装
│   │   ├── d3d12_bridge.h/.cpp  # D3D12 共享堆 / 共享围栏零拷贝桥接与看门狗
│   │   ├── hook.cpp             # voltanr_hook.dll（COM VTable Hook + 热键 + OSD）
│   │   ├── loader.cpp           # dlss5.exe（XXMI 风格 DIRECT / HOOK 加载器）
│   │   ├── hook_ipc.h           # 跨权限共享内存与事件 IPC 定义
│   │   ├── voltanr.cpp          # voltanr.exe（备选零注入桌面捕获覆盖层主机）
│   │   ├── vdcli.cpp            # 离线单帧/压测 CLI
│   │   └── fakegame.cpp / 12.cpp# D3D11 / D3D12 回归测试宿主
│   └── tools/                   # 构建脚本、性能分析与全套自动化验证脚本
└── scripts/
    └── setup_v100_gpu.ps1       # 配置 Windows 高性能 GPU 偏好（锁定 V100）
```

---

## 已知限制与故障排查

- **仅支持 SDR 输出（不支持 HDR10 PQ / scRGB）**：若游戏开启 HDR，后台缓冲可能是 `R10G10B10A2`（PQ 编码）或 `RGBA16F`（scRGB）。前者会被误当成 sRGB 导致色彩异常，后者会在日志中提示 `back buffer format 10 is not supported`。使用前请在游戏内关闭 HDR。
- **日志提示 `ignoring swapchain on non-CUDA adapter`**：说明游戏正在核显或其他显卡上渲染，无法与 V100 共享显存。请在 Windows 图形设置中将该游戏指定为高性能 GPU（V100）后重启游戏。
- **`DIRECT` 注入报错 `VirtualAllocEx failed (error 5)`**：部分 Steam DRM 或启用进程缓解策略的游戏（如 `tlou-i.exe`）会在进程初创瞬间拒绝跨进程内存分配，改用 `--mode hook`（支持启动前预挂与运行中热挂载）即可绕过该问题。
- **时序与复用说明**：由于不接入游戏内部运动矢量，当前采用 `temporal=zero` 历史模式；开启 `--reuse 1` / `2` 可进一步提高帧率，但在镜头极速甩动时可能出现轻微 1 帧光影滞后，可随时按 `Ctrl+Alt+F5` 切回 `1/1`。
- **WDDM 下的网络耗时读数**：在部分游戏或 `reuse > 0` 场景下，WDDM 会将游戏下一帧 D3D12 渲染与 CUDA 推理交替调度，导致 OSD 中的 `ms` 读数包含穿插进来的 D3D12 时间片（此时纯网络耗时未变，实际总帧率通常反而更高）。
- **免责声明**：本项目的进程内 Hook 方案（`dlss5.exe` / `voltanr_hook.dll`）仅供技术研究与本地单机/个人环境测试；在启用反作弊的联网游戏中使用任何 DLL 注入均存在潜在账号风控风险，请自行评估并承担责任。本仓库不包含任何 NVIDIA 专有二进制或模型权重文件。
