# Volta DLSS 5 ReShade 插件指南

**简体中文** | [English](ReShade.en.md)

`volta-dlss5.addon64` 是面向 **NVIDIA Volta（Tesla V100 / Titan V）** 的 ReShade 64 位插件，支持 **D3D11 与 D3D12** 游戏以及 **SDR、HDR10 与 scRGB** 画面输出，内置中英双语配置面板、外观与多遍调节、滤镜排序及 D3D12 超分管线接入。请在允许加载插件与模组的单机游戏中使用。

---

## 目录

- [安装与部署](#安装与部署)
  - [用安装器部署](#用安装器部署)
  - [检查与修复](#检查与修复)
  - [从源码仓库部署](#从源码仓库部署)
  - [外部注入 ReShade（不修改游戏目录）](#外部注入-reshade不修改游戏目录)
  - [手动安装](#手动安装)
- [进游戏检查与热键](#进游戏检查与热键)
- [外观与精细调整](#外观与精细调整)
- [选择接入方式与执行位置](#选择接入方式与执行位置)
- [配置文件参考（ReShade.ini）](#配置文件参考reshadeini)
- [排查与卸载](#排查与卸载)

---

## 安装与部署

### 用安装器部署

退出游戏，将发行压缩包完整解压到独立目录，运行 `Volta-Setup.exe`。窗口右上角可切换简体中文或英文。

- **标准包（`Volta-DLSS5-ReShade.zip`）**：自动查找已有的 `vdlss_small.pack`，也可点击「浏览 / Browse」选择自备的 [Small 模型包或逻辑权重](ModelTool.md)。安装器在本机 CPU 完成模型转换与校验，并按需下载校验 ReShade 6.8.0 完整插件版与 OptiScaler（缓存于 `%LOCALAPPDATA%\Volta-DLSS5\runtime-cache`）。
- **离线一键包（`Volta-DLSS5-ReShade-OneClick.zip`）**：包含 Small 模型、ReShade 与所需运行库。请保持 `Volta-Data` 与 `Volta-Setup.exe` 同级，全程无需联网或另选模型。

**操作步骤：**

1. 点击「浏览 / Browse」选择实际渲染画面的游戏主程序 EXE（避开启动器）。保持「自动检测 / Automatic」，核对「安装预览 / Installation plan」中识别出的接入方案。
   - 检测到 `nvngx_dlss.dll` 或 `sl.dlss.dll` 时，优先配置 **DLSS → XeSS**（由 OptiScaler 接管，保留游戏原生 DLSS DLL）。
   - 同时扫描并列出符合接口与版本要求的原生 FSR 和原生 XeSS；未通过校验的库会被跳过并保留原件。
2. 点击「安装 / Install」（已有安装时显示「更新 / Update」）。
   - 每次涉及替换或还原游戏原版超分库、或启用备用加载槽位（`winmm.dll`）时，安装器都会弹出确认框列出涉及的文件、操作与备份目录。
   - 默认选项为「不同意，取消操作 / No, cancel」；核对无误后选择「同意本次更改 / Allow these changes」才会写入游戏目录。
   - 若只希望在 Present 阶段处理最终画面、不接入超分接口，可选择「仅 Present / Present only」。
3. 启动游戏，在游戏画质菜单中选择预览列出的超分技术（使用 OptiScaler 接管时在游戏内选 **DLSS**）。安装器不会修改游戏自身的画质选项。进入游戏后按 `Home` 打开 **Volta DLSS 5** 标签页确认运行状态。

> 安装器会自动扫描游戏目录及常见的虚幻引擎 `Plugins` 目录。若已知游戏从其他目录加载 DLSS，可在安装器中手动选择「DLSS 接管 / DLSS via OptiScaler」。各超分接口的版本要求与处理细节见[D3D12 超分适配器指南](UpscaleAdapters.md)。

### 检查与修复

退出游戏，在 `Volta-Setup.exe` 中选择上次安装时的同一游戏 EXE，点击 **检查与修复 / Check & Repair**：

1. 首先执行**只读检查**，核对安装记录、受管文件哈希、接管配置及原始备份完整性，并列出缺失项或冲突项。检查通过代表文件完整，实际生效的超分接口仍需进入游戏确认。
2. 发现问题时，核对报告后再点击 **修复 / Repair**。修复沿用上次安装方案，可补齐缺失的受管文件并修正受支持的接管配置（需要可用的 Small 模型）；检查与卸载无需模型。若需加入游戏新增的超分接口，请点击「返回预览 / Back to plan」后执行「更新 / Update」。
3. 若游戏更新改写了原版库、受管适配器或原始备份损坏，安装器会主动停止以保护文件。请保留报告与备份并先核对游戏版本，切勿用旧备份覆盖更新后的游戏文件。

### 从源码仓库部署

先按[主仓库说明](../README.md#从源码构建打包与回归测试)准备 `tools/reshade-sdk/bin/ReShade64.dll`、编译原生目标并生成模型包（`--pack` 默认指向 `build/packs/vdlss_small.pack`）。需要接管 DLSS 时还需准备对应版本的 OptiScaler（`--optiscaler` 默认指向 `build/optiscaler-pinned`）。

退出游戏，在仓库根目录先用 `--dry-run` 预览操作，再执行正式部署：

```powershell
$game = "D:\Games\Example\Game.exe"
.\tools\venv\Scripts\python.exe tools/install_reshade.py $game --dry-run
.\tools\venv\Scripts\python.exe tools/install_reshade.py $game
```

若预览输出包含 `--approve <哈希>`（涉及改动游戏原版超分库或启用 `winmm.dll`），确认清单无误后将**本次预览输出的完整 `--approve …`** 附加到原命令末尾再执行；目标文件或操作发生变化后须重新预览获取新授权值。

| 命令行选项 | 说明 |
| :--- | :--- |
| `--mode auto`（默认） | 优先配置检测到的 DLSS 接管，同时接入符合条件的原生 FSR / XeSS；均未检测到时仅部署 Present |
| `--mode present` | 仅部署 ReShade、插件、标记滤镜与模型包；切回此模式会还原安装器管理的超分适配器 |
| `--mode dlss` | 显式配置 DLSS 接管，并同时检测原生 FSR / XeSS |
| `--check` | 只读检查当前安装的完整性与备份状态 |
| `--repair` | 按原安装方案修复缺失或配置异常的受管文件（建议先配合 `--dry-run` 预览） |
| `--uninstall` | 还原备份并移除安装器管理的全部文件（建议先配合 `--dry-run` 预览） |

`Volta-Setup.exe` 也支持相同的无界面命令行参数（安装需显式加 `--install`，可用 `--model <path>` 指定权重或模型包），执行日志与授权值写入 `%LOCALAPPDATA%\Volta-DLSS5\setup.log`。

**加载器文件名说明**：接管 DLSS 时通常由 OptiScaler 充当 `dxgi.dll` 并链式加载同目录的 `ReShade64.dll`。若游戏目录已存在其他 `dxgi.dll` 且 `winmm.dll` 空闲，安装器经确认后会使用 `winmm.dll` 加载 OptiScaler 并保留原 `dxgi.dll`。未接管 DLSS 时由 ReShade 提供 `dxgi.dll`。遇到不兼容的已有加载器时安装器会停止而不覆盖。

### 外部注入 ReShade（不修改游戏目录）

对于不希望向游戏目录写入任何文件的 D3D12 游戏，可将 ReShade 与插件放在游戏目录之外的独立文件夹中，由 `dlss5.exe --reshade` 在进程启动时直接注入：

1. 在独立文件夹中放入：
   - 将 ReShade 6.8.0+ 完整插件版的 `ReShade64.dll` 重命名为 `ReShade64.asi`（防止 ReShade 回退到游戏目录读取配置）；
   - `volta-dlss5.addon64`、`vdlss_small.pack` 与 `reshade-shaders\Shaders\VoltaDLSS5.fx`；
   - 指向当前目录的 `ReShade.ini`（设置 `[ADDON] AddonPath=.` 及相对搜索路径）。
2. 启动注入器等待游戏拉起：

```powershell
.\build\native\dlss5.exe --elevate --target YourGame.exe --reshade "D:\Volta-Data\ReShade64.asi" --timeout 300
```

> 源码仓库另提供 [`tools/package_inject_packs.py`](../tools/package_inject_packs.py)，可为《白银之城》与《异环》构建自带校验与图形界面的独立外部注入包。

### 手动安装

1. 为目标游戏安装 [ReShade](https://reshade.me/) 6.8.0 或更高版本的**完整插件支持版（with full add-on support）**。
2. 将 `volta-dlss5.addon64` 复制到 ReShade 插件目录（通常与游戏加载的 ReShade DLL 同级）。
3. 将 `vdlss_small.pack` 放在插件旁，或放到共享目录 `%LOCALAPPDATA%\Volta-DLSS5\`（也可通过 `ReShade.ini` 的 `PackPath` 指定路径）。
4. 如需在滤镜之间指定自定义执行位置，将 `reshade-shaders\Shaders\VoltaDLSS5.fx` 放入 ReShade 的着色器搜索目录。

> 仅复制 `.addon64` 不会安装 OptiScaler 或原生超分适配器。如需手动接入超分接口，请参阅[D3D12 超分适配器指南](UpscaleAdapters.md)。

---

## 进游戏检查与热键

### 进游戏检查

1. 确认游戏运行在 Volta 显卡上（无输出计算卡需在 Windows 图形设置中将游戏主程序设为「高性能」）。
2. 按 `Home` 打开 ReShade 界面并切换到 **Volta DLSS 5** 标签页（若为浮动小窗，拖至顶部标签栏即可停靠）。
3. 核对顶部状态栏显示的图形接口（`D3D11` / `D3D12`）、输出分辨率、像素格式、色彩空间（`SDR` / `HDR10` / `scRGB`）与推理耗时。
4. 若接入了超分适配器，核对「检测到的游戏输入」与「超分后端」：OptiScaler DLSS 接管通常显示 `DLSS` → `XeSS`（或 `FSR` / `原生 1:1`），原生 FSR / XeSS 则输入与后端相同。
5. 默认使用「接入方式：自动检测」与「NR 执行位置：自动」：兼容的 D3D12 场景在连续获得稳定的场景纹理、运动矢量与深度后自动切入「超分后」；启动时无可用深度则保持在 `Present · 滤镜前`。
6. 建议先测试 `1280×720`、每帧运行，按 `Ctrl+Alt+F11` 开启分屏对比（左半屏为原画，右半屏为 DLSS 5）。
7. 开启 HDR 时若画面整体偏亮或偏暗，将「精细调整 → HDR 基准白」调整至与游戏内的 Paper White 数值一致。

> D3D11 模式通过同卡 D3D12 共享纹理与共享围栏接入推理管线，要求驱动支持 `ID3D11Device5` / `ID3D11DeviceContext4` 且游戏使用单采样后台缓冲。

### 插件快捷键

在游戏窗口位于前台时生效（ReShade 界面打开时同样响应）：

| 快捷键 | 功能 |
| :--- | :--- |
| `Ctrl+Alt+F10` | 开关 DLSS 5 |
| `Ctrl+Alt+F11` | 切换分屏对比（左原画 / 右 DLSS 5） |
| `Ctrl+Alt+F7` | 开关左上角性能统计 OSD（绘制在滤镜之后） |
| `Ctrl+Alt+F6` | 导出诊断帧至 `volta-dlss5-dump\frameNNN`（可在 `DumpDir` 中修改路径） |

---

## 外观与精细调整

面板语言默认跟随 ReShade 界面语言（ReShade 未指定时参考 Windows 显示语言）。如需固定语言，在 `ReShade.ini` 的 `[VOLTA-DLSS5]` 下写入 `Language=zh-CN` 或 `Language=en`，留空恢复自动检测。

| 面板选项 | 配置键 | 范围与说明 |
| :--- | :--- | :--- |
| NR 强度 / NR strength | `Intensity` | `0.00–1.00`（默认 `1.00`）。所有遍推理完成后，控制最终结果与游戏原画的混合比例。 |
| NR 风格 / NR style | `Style` | `0` 标准（Standard）、`1` 自然（Natural）、`2` 电影（Cinematic）。 |
| NR 局部色调 / NR local tone | `Tone` | `0.00–1.00`（默认 `1.00`）。调整局部光照与对比度。 |
| NR 结构 / NR structure | `Structure` | `0.00–1.00`（默认 `1.00`）。调整模型对几何细节与纹理结构的改动程度。 |
| NR 皮肤 / NR Skin | `Skin` | 整数 `0–100`（默认 `100`）。调低可减少对人物面部的改动；设为 `0` 仍可能受整体光照与色调影响。 |
| NR 多遍处理 / NR Passes | `Passes` | 整数 `1–4`（默认 `1`）。同一帧连续执行 1–4 遍推理，每一遍以上一遍的输出作为输入，会相应增加 GPU 耗时。 |
| 多遍增量 / Multi-Pass Delta | `DeltaPasses` | `0.00–3.00`（默认 `0` 关闭）。在 sRGB 空间额外叠加最后一遍的改动，单遍模式下也可用，**不增加推理次数**。 |
| 精细调整 → 编辑强度 / Edit Strength | `EditStrength` | `0.00–2.00`（默认 `1.00`），各遍共用。每遍结束后缩放亮度与色彩变化幅度，再传给下一遍。 |
| 精细调整 → HDR 基准白 / HDR white | `HdrWhite` | `80–500` 尼特或自动（`0`）。自动为 `203` 尼特（scRGB 且显示器未开 HDR 时为 `80` 尼特）。 |

### 逐遍独立设置

将「NR 多遍处理」设为 `2` 或更高后，可展开对应遍次的折叠栏并取消勾选「跟随第 1 遍 / Same as Pass 1」，即可为第 2–4 遍分别指定独立的风格、局部色调、结构与皮肤值；重新勾选跟随时会保留此前填写的自定义值。在 `ReShade.ini` 中手动配置时，设 `Pass2FollowPass1=0` 并设置 `Pass2Style`、`Pass2Tone`、`Pass2Structure`、`Pass2Skin`（第 3、4 遍对应 `Pass3*`、`Pass4*` 前缀）。

### 编辑强度与多遍增量的计算方式

- **编辑强度（`EditStrength`）**：按各颜色通道在线性亮度中的曝光档数变化进行缩放（例如通道亮度从 `0.1` 变为 `0.2` 即增加 1 档，设为 `2.0` 时变为增加 2 档即 `0.4`），接近纯黑区域平滑过渡为线性调整以避免暗部噪点放大。
- **多遍增量（`DeltaPasses`）**：取最后一遍的输入 $A$ 与输出 $B$ 在 sRGB 空间的差值，计算 $\operatorname{clamp}(B + k \cdot (B - A),\ 0,\ 1)$ 后再按「NR 强度」与原画混合。若边缘或高光过强，可适当降低增量值。

---

## 选择接入方式与执行位置

### 读懂状态栏

面板中的「检测到的游戏输入」显示最近 1 秒内观测到的游戏超分调用，其下方显示 NR 实际采用的路径与超分前后尺寸。游戏帧生成、异步计算队列或不兼容纹理可能导致超分数据无法连续对齐，此时保持「接入方式：自动检测」与「NR 执行位置：自动」即可自动回退到 Present 稳定处理，同时不影响游戏自身超分工作。左上角性能统计的推理耗时每 0.5 秒平滑刷新一次。

### 接入方式（`Route`）与 DLSS 超分输出

- **自动检测（默认）**：自动跟随已接通的 DLSS、FSR 或 XeSS 接口；无可用超分数据时在 Present 运行。
- **锁定 DLSS / FSR / XeSS**：仅接收选定的超分接口；若游戏实际调用了其他接口，插件暂停 NR 并提示。
- **Universal Present**：忽略全部超分适配器，直接在 Present 阶段处理最终帧。
- **DLSS 超分（`DLSS output`）**：在通过安装器或[专用 OptiScaler 配置](UpscaleAdapters.md#在面板选择-dlss-接管后的处理方式)接管 DLSS 时显示，可选 **关闭（原生 1:1 直通）/ FSR / XeSS**，修改后需重启游戏生效。「关闭」请求原生分辨率直通并保留运动矢量与 NR（不做时域抗锯齿）；若游戏仍输出低于目标尺寸的画面或纹理格式不兼容，自动由 XeSS 放大并提示。

### 执行位置（`Position`）

| 期望的画面处理顺序 | NR 执行位置 | 条件 |
| :--- | :--- | :--- |
| 低分辨率场景 → NR → 超分 → 滤镜 | **超分前** | D3D12，兼容适配器、颜色与运动纹理 |
| 超分 → NR → 游戏后续绘制（HUD） → 滤镜 | **超分后** | D3D12，兼容适配器、输出与运动纹理 |
| 最终画面 → NR → 滤镜 | **Present · 滤镜前** | D3D11 或 D3D12 |
| 最终画面 → 滤镜 → NR | **Present · 滤镜后** | D3D11 或 D3D12 |
| 部分滤镜 → NR → 其余滤镜 | **Present · 自定义位置** | D3D11 或 D3D12，启用 `VoltaDLSS5.fx` |
| 自动择优（默认） | **自动** | 场景、运动与深度稳定后进入「超分后」，否则使用 `Present · 滤镜前` |

**使用自定义标记位置**：将 `reshade-shaders\Shaders\VoltaDLSS5.fx` 放入 ReShade 着色器目录，在 ReShade 主页启用 `VoltaDLSS5`（面板中也提供一键启用按钮），将其拖动到滤镜列表中的目标位置。排在它上方的滤镜先于 DLSS 5 生效，排在它下方的滤镜作用在 DLSS 5 结果上；标记本身不绘制任何像素。若未启用滤镜或未启用 `VoltaDLSS5`，插件按「滤镜前」运行并在面板说明原因。

### 延迟、HUD 与自动回退行为

- **超分前 / 超分后**：每帧固定按设定遍数推理（不使用 Present 复用），将上一帧算出的 NR 增量沿当前运动矢量投影到当前帧场景，底图始终为当前帧，仅 NR 增量延迟 1 帧。超分后绘制的 HUD 不参与场景推理。
- **Present（滤镜前 / 滤镜后 / 自定义位置）**：处理包含游戏界面的最终帧，默认同帧推理，可选 `1/2` 或 `1/3` 复用周期以换取更高帧率；可与已接入的超分运动矢量同时使用（需要同帧增强且保留运动矢量时：接入方式选「自动检测」、位置选「Present · 滤镜前」、网络运行选「每帧」、模型历史帧选「自动」）。
- **深度与重置回退**：自动位置首次切入「超分后」需要连续有效的场景、运动矢量与深度。切入后若仅深度短暂中断，插件保持在超分后继续以运动矢量和原色比较对齐，连续两帧恢复深度后自动重启深度遮挡检测；若场景或运动矢量失效、或游戏连续请求历史重置，则平滑回退至 `Present · 滤镜前`。手动锁定「超分前」或「超分后」且条件不满足时，插件暂停 NR。

---

## 配置文件参考（`ReShade.ini`）

插件配置保存在 `ReShade.ini` 的 `[VOLTA-DLSS5]` 节：

| 键 | 类型 / 取值 | 说明 |
| :--- | :--- | :--- |
| `Enabled` | `0` / `1` | 总开关（默认 `1`） |
| `View` | `0` / `1` / `2` | `0` NR、`1` 原始、`2` 分屏对比 |
| `Intensity` / `Tone` / `Structure` | `0.0..1.0` | 整体混合强度、局部色调、结构（默认 `1.0`） |
| `Style` | `0` / `1` / `2` | `0` Standard、`1` Natural、`2` Cinematic |
| `Skin` | `0..100` | NR 皮肤强度（默认 `100`） |
| `Passes` | `1..4` | 每帧连续推理遍数（默认 `1`） |
| `Pass2FollowPass1` | `0` / `1` | 第 2 遍是否跟随第 1 遍（默认 `1`）；设为 `0` 时读取 `Pass2Style`、`Pass2Tone`、`Pass2Structure`、`Pass2Skin`（第 3、4 遍为 `Pass3*`、`Pass4*`） |
| `EditStrength` | `0.0..2.0` | 每遍后的编辑强度缩放（默认 `1.0`） |
| `DeltaPasses` | `0.0..3.0` | 多遍增量叠加倍率（默认 `0.0` 关闭） |
| `Width` / `Height` | 整数 | 锁定推理分辨率（须为模型包中的档位）；`0` 表示自动选择（不超过 `MaxHeight`，默认 `1080`） |
| `Reuse` | `0` / `1` / `2` | Present 模式下每次推理后复用 Delta 的帧数（`0` = 每帧、`1` = 1/2、`2` = 1/3）；超分前/后固定每帧推理 |
| `Temporal` | `0` / `1` / `2` | 模型历史帧：`0` 关闭、`1` 零运动、`2` 自动（默认，有兼容 D3D12 运动矢量时启用） |
| `Route` | `0..4` | `0` 自动检测（默认）、`1` DLSS、`2` FSR、`3` XeSS、`4` Universal Present |
| `Position` | `0..5` | `0` 滤镜前、`1` 滤镜后、`2` 自定义位置、`3` 超分前、`4` 超分后、`5` 自动（默认）；`Route=4` 仅支持 `0..2` |
| `OptiScalerDlssOnly` | `0` / `1` | 在专用 OptiScaler 仅接收 DLSS 配置下将内部后端调用绑定为 DLSS 输入（DLSS 接管部署时为 `1`，单独安装为 `0`） |
| `ManageDlssOutput` | `0` / `1` | 允许面板读写专用 OptiScaler 配置中的超分输出与渲染比例（DLSS 接管部署时为 `1`） |
| `HdrWhite` | `0` 或 `80..500` | HDR 基准白亮度（尼特）；`0` 为自动（`203`，非 HDR 显示器上的 scRGB 为 `80`） |
| `ShowStats` | `0` / `1` | 左上角性能统计开关 |
| `PackPath` / `DumpDir` | 路径字符串 | 模型包路径与诊断帧目录（相对路径以插件所在目录为基准） |
| `Language` | `zh-CN` / `en` / 空 | 面板语言，留空自动跟随 ReShade 或 Windows 显示语言 |

---

## 排查与卸载

- **提示「模型包未找到」**：确认 `vdlss_small.pack` 位于插件旁或 `%LOCALAPPDATA%\Volta-DLSS5\`，或检查 `ReShade.ini` 中的 `PackPath`。模型包就位后插件会自动重新加载，无需重启游戏。
- **状态显示「待命中」**：说明同一 D3D12 游戏已被 `dlss5.exe`（`voltanr_hook.dll`）接管。如需改由 ReShade 插件处理，关闭 `dlss5.exe` 后重启游戏。
- **诊断与日志**：ReShade 运行日志位于 `ReShade.log`（搜索 `Volta DLSS 5`、`NR scene active`、`D3D12 motion vectors active`）；按 `Ctrl+Alt+F6` 可导出本地诊断帧。
- **卸载（安装器 / 脚本部署）**：退出游戏，在 `Volta-Setup.exe` 中选择同一游戏 EXE，点击 **卸载 / Uninstall** 并确认（或执行 `install_reshade.py <Game.exe> --uninstall`）。卸载会按安装记录还原备份的原文件并移除全部受管文件。所有备份与安装记录存放在 `%LOCALAPPDATA%\Volta-DLSS5\reshade-backups`。
- **卸载（手动部署 / 外部注入）**：手动部署时先还原宿主库路径与 OptiScaler 配置，退出游戏后仅删除新增文件即可保留原有 ReShade 预设；外部注入模式不修改游戏目录，直接删除解压出的独立文件夹即可完成清理。
