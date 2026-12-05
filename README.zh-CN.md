<div align="center">

# Unstrung · 无弦

**基于 Rust + Tauri + Three.js 的因果演奏与 13 通道多乐器声学引擎**

[![CI](https://github.com/Lena-Lyn/unstrung/actions/workflows/ci.yml/badge.svg)](https://github.com/Lena-Lyn/unstrung/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#开源协议与声明)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](https://www.rust-lang.org/)
[![Desktop](https://img.shields.io/badge/Desktop-Tauri%20v2%20%2B%20Three.js-1e293b.svg)](https://v2.tauri.app/)
[![Audio](https://img.shields.io/badge/Audio-13--Ch%20cpal%20(%3C5ms)-22c55e.svg)](#仓库与系统架构)
[![Repertoire](https://img.shields.io/badge/Scores-8%20Public--Domain%20Works-a855f7.svg)](#内置公版曲库8-首钢琴与多乐器谱面)

[English](./README.md) | **简体中文**

</div>

> 「潜不解音声，而畜素琴一张，无弦，每有酒适，辄抚弄以寄其意。」——《晋书·陶潜传》

<p align="center">
  <img src="./docs/media/stage-unified-instrument.png" alt="Unstrung 统一乐器 3D 舞台实机截图 — 欧拉 Tonnetz 和声阵列、乐句弧线与 88 键实时镜像" width="100%" />
  <br />
  <sub><b>统一乐器 3D 舞台（实机渲染）</b> — 左侧为欧拉 Tonnetz 六边形和声区，中央为乐句张力曲线，右侧为曲面背光演奏键与实时乐句轨迹弧，底部为 88 键同步镜像条。</sub>
</p>

---

## 实机画面

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/media/stage-concert-grand.png" alt="Unstrung 778 网格三角钢琴 3D 舞台实机截图" width="100%" />
      <br />
      <sub><b>音乐会三角钢琴 3D 舞台（CC0，778 个网格）</b><br/>演奏德彪西《月光》时的实时键位与踏板联动（50 个并发复音）。</sub>
    </td>
    <td width="50%" align="center">
      <img src="./docs/media/repertoire-multi-instrument.png" alt="Unstrung 多乐器公版曲库与离线音频导出实机截图" width="100%" />
      <br />
      <sub><b>多乐器公版曲库与一键离线导出</b><br/>内置 8 首公版钢琴、古典吉他、古筝、琵琶、日本筝与长笛谱面，支持直接导出 <code>.wav</code> / <code>.m4a</code>。</sub>
    </td>
  </tr>
</table>

---

## 核心思路：职责边界拆分

现有音乐软件通常落在两个极端：要么要求先学几年五线谱和乐器指法，要么干脆交给黑盒 AI 直接生成一整段无法修改的音频。**Unstrung（无弦）** 把问题拆成了清晰的边界：

- **确定性引擎（System 1）**：负责和声结构、声部进行、13 通道多乐器实时音频渲染（`cpal`）、乐句弹性量化、乐句弧线力度塑形，以及无损动作序列与 MIDI 读写。
- **演奏者本人（System 2）**：只负责时间、停顿、呼吸、强弱起伏与实时听觉判断，不需要背指法或五线谱。
- **零输入因果硬门控**：你不碰键盘、鼠标或传感器，乐句就停在原地等待；所有声音都由你的实时动作直接触发，而不是背后自动播放的伴奏轨道。

每次演奏都可以无损导出为可编辑的物理动作序列（`.unstrung-act`）、标准 MIDI（`.mid`）或离线渲染的 48 kHz 立体声音频（`.wav`，macOS 支持 `.m4a`）。

---

## 仓库与系统架构

所有实时状态机、音频合成、持久化存储和协议定义都集中在 Rust 工作区（`crates/`）中；前端（`apps/desktop/web`）只负责 3D 展示、输入转发与设置面板，没有任何重复的音频引擎或乐理逻辑。

<p align="center">
  <img src="./docs/media/architecture.svg" alt="Unstrung 系统边界与信号架构图" width="100%" />
</p>

```text
unstrung/
├── ARCHITECTURE.md               # 架构契约、模块边界与工程约束
├── NOTICE                        # 公版曲目说明、CC0 3D 资产归属与商标免责声明
├── config.example.toml           # 便携 13 通道配置模板
├── scripts/
│   └── setup_soundfonts.py       # 一键拉取开源 MIT 音色并生成 config.local.toml
├── assets/
│   ├── repertoire/               # 8 首公版/传统多乐器谱面
│   └── soundbanks/manifest.json  # 开源 SF2 / SFZ 音色清单
├── crates/
│   ├── unstrung-protocol/        # 领域结构、配置 Schema、WS/HTTP 协议、MARW v1 编解码
│   ├── unstrung-theory/          # 和声映射、乐句弹性门、力度弧线、MIDI 读写、风格指纹
│   ├── unstrung-audio/           # 无锁 cpal 实时音频、SF2/SFZ/EXS24 加载器、混响、离线导出、麦克风气息/哼唱录音
│   ├── unstrung-conductor/       # 因果指挥状态机、双手防误触动力学、打字演奏、MARW CPU 推理、动作录制回放
│   ├── unstrung-providers/       # 分层配置加载、SQLite 曲库与版本存储、OpenAI 兼容 LLM 客户端、GPU Worker 客户端
│   └── unstrung-server/          # 可嵌入 UnstrungRuntime 与独立 unstrung-engine 服务（WS + REST + OSC）
├── apps/desktop/
│   ├── web/                      # React 19 + Three.js 3D 舞台、纯净播控视图、固定 Tonnetz、中英双语
│   └── src-tauri/                # Tauri v2 桌面端外壳（内嵌 unstrung-server）
├── services/gpu-worker/          # 可选 Python FastAPI 计算服务（CUDA / MPS / CPU）：哼唱转谱、多轨分离、MARW 标定
└── firmware/pico_fsr_reference/  # Raspberry Pi Pico + FSR 250 Hz 连续压感硬件参考固件
```

---

## 内置公版曲库（8 首钢琴与多乐器谱面）

`assets/repertoire/` 下的全部内置曲目均为公版古典或传统民乐作品，加载时自动匹配各自原生乐器通道（0–12）：

| 文件 | 曲目 | 原生通道分配 |
| :--- | :--- | :--- |
| `canon_variation.unstrung.json` | 帕赫贝尔《D 大调卡农变奏》 | 钢琴（Ch 0） |
| `moonlight_sonata.unstrung.json` | 贝多芬《月光奏鸣曲 · 第一乐章》 | 钢琴（Ch 0） |
| `clair_de_lune.unstrung.json` | 德彪西《月光》 | 钢琴（Ch 0）、竖琴（Ch 10）、弦乐（Ch 1） |
| `gymnopedie_no1.unstrung.json` | 萨蒂《裸体歌舞第 1 号》 | 钢琴（Ch 0） |
| `romance_de_amor_guitar.unstrung.json` | 西班牙传统《爱的罗曼史》 | 古典吉他（Ch 6）、弦乐（Ch 1） |
| `fisherman_song_guzheng.unstrung.json` | 中国古曲《渔舟唱晚》 | 古筝（Ch 3）、长笛（Ch 8） |
| `spring_river_pipa.unstrung.json` | 中国古曲《春江花月夜》 | 琵琶（Ch 5）、古筝（Ch 3）、长笛（Ch 8） |
| `sakura_koto_flute.unstrung.json` | 日本传统《樱花变奏曲》 | 日本筝（Ch 12）、长笛（Ch 8）、弦乐（Ch 1） |

个人持有的 MIDI 或谱面可通过界面曲库抽屉在本地导入，或放入已被 `.gitignore` 忽略的 `assets/repertoire/local/` 目录，切勿将受版权保护的现代乐谱提交至公开仓库。

---

## 快速开始（无需任何商业宿主软件）

> **不想自己配环境编译？** 发布版本标签（如 `v0.1.0`）后，可直接前往 [GitHub Releases](https://github.com/Lena-Lyn/unstrung/releases) 下载 macOS（`.dmg`）、Windows（`.exe` / `.msi`）或 Linux（`.AppImage` / `.deb`）安装包，再执行下面第 1 步拉取免费开源音色即可出声。

### 环境要求
- Rust 工具链（`1.85+`，Edition 2024）
- Node.js `20+` 与 `pnpm`
- Python `3.11+`（拉取开源音色仅用标准库；仅运行可选 GPU Worker 时需要 `uv`）

### 1. 一键拉取开源 MIT 音色并生成本地配置

```bash
# 下载 MIT 协议的 MuseScore_General.sf2（约 206 MB）并生成全 13 通道 ./config.local.toml
python3 scripts/setup_soundfonts.py --locale zh-CN

# 如需轻量版（约 30 MB）：
python3 scripts/setup_soundfonts.py --pack generaluser --locale zh-CN
```

*(若本机已有合法购买或下载的 SFZ / macOS EXS24 音色库，可直接在 `config.local.toml` 的 `[[soundbanks]]` 中指向本地路径。)*

### 2. 构建前端并启动引擎（浏览器模式）

```bash
cd apps/desktop/web && pnpm install && pnpm run build && cd ../../..
cargo run --release -p unstrung-server -- --web-dist ./apps/desktop/web/dist
```

浏览器打开 `http://127.0.0.1:17888` 即可使用。

### 3. 启动独立桌面端（Tauri v2）

```bash
cd apps/desktop/web && pnpm install && pnpm run build && cd ../src-tauri
cargo run --release
```

### 4. 可选：接入 OpenAI 兼容 LLM 或独立 GPU 计算节点
- **LLM（可选）**：在应用内打开「设置」，将接口指向 Ollama（`http://127.0.0.1:11434/v1`）、LM Studio（`http://127.0.0.1:1234/v1`）、vLLM 或任意 OpenAI 兼容 API。不配置时软件以纯离线确定性模式稳定运行。
- **GPU 计算 Worker（可选）**：
  ```bash
  cd services/gpu-worker
  uv venv && source .venv/bin/activate
  uv pip install -e ".[dev]"
  # 按需安装重算力依赖：uv pip install -e ".[cuda,separation,transcription]"
  unstrung-gpu-worker --host 0.0.0.0 --port 17891
  ```

---

## 工程现状与已知边界（实话实说）

本仓库不隐藏尚未解决的物理或模型局限，也不在生产路径里用假数据冒充成功：

| 模块 | 当前状态 | 说明与边界 |
| :--- | :--- | :--- |
| 13 通道实时音频引擎（`cpal` + SF2/SFZ/EXS24） | 可用 | 有线音频输出延迟低于 5 ms；缺失音色时明确报错，不做静默降级 |
| 多乐器演示、自由指挥演奏、打字即兴演奏 | 可用 | 切曲自动按谱面原生通道路由并同步调整通道增益 |
| 无损动作序列 `.unstrung-act` / `.mid` / 离线音频导出 | 可用 | 离线渲染复用真实多通道采样器与混响链（支持 `.wav`，macOS 支持 `.m4a`） |
| 连续模拟硬件输入（MIDI/MPE、手柄、磁轴 HID、Force Touch、Pico+FSR） | 可用 | 原生 Rust 硬件总线与配置化标定参数 |
| 离线 5–10 秒哼唱 → `torchcrepe` 提取 → LLM 多段编曲 | 实验阶段 | 工程链路已通，但生成结果的音乐完成度仍偏规则模板草稿 |
| LLM 编写非钢琴乐器谱面 | 能力有限 | 当前 LLM schema 仅开放 5 种乐器，且输出离散 MIDI 音符，尚未建模弓压、气息、滑音等连续技法 |
| 实时 10 ms 闭口鼻哼当场起音触发 | 主动放弃 | 闭口鼻音缺乏清晰声学起音瞬态，实时触发必然在延迟与误触间死锁；实时麦克风仅保留连续气息强弱调制 |
| 歌声合成 / 音色转换（SVS / SVC） | 仅保留外部接口 | 需用户自行部署外部推理服务并在配置中填入地址 |

---

## 本地验证命令

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --manifest-path apps/desktop/src-tauri/Cargo.toml
cd apps/desktop/web && pnpm exec tsc --noEmit && pnpm run build
```

## 开源协议与声明

本项目采用 **MIT**（[LICENSE-MIT](./LICENSE-MIT)）或 **Apache-2.0**（[LICENSE-APACHE](./LICENSE-APACHE)）双许可，你可以任选其一使用。
第三方 CC0 资产归属、公版曲库范围与商标声明请见 [NOTICE](./NOTICE) 与 [apps/desktop/web/public/assets/THIRD_PARTY_ASSETS.md](./apps/desktop/web/public/assets/THIRD_PARTY_ASSETS.md)。
