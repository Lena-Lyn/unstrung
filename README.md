# Unstrung (无弦)

> *"He did not know notation or strings, yet kept a stringless zither, moving his hands over it whenever moved to express what was in his mind."* — Book of Jin, Biography of Tao Yuanming (4th century)

**English** | [简体中文](./README.zh-CN.md)

**Unstrung** is a cross-platform Rust + Tauri + Three.js musical performance and arrangement engine designed around a strict boundary separation:
- **Deterministic engine (System 1)**: harmonic structure, voice-leading, 13-channel multi-instrument audio rendering (`cpal`), elastic phrase quantization, velocity phrase-arc shaping, and lossless action-sequence / MIDI I/O.
- **Human performer (System 2)**: timing, phrasing, pauses, dynamics, tension shifts, and aesthetic judgment — without requiring years of staff-reading or instrument fingering drills.
- **Strict zero-input causal hard gate**: when the performer stops moving or pressing, the engine stops advancing. Sound is caused directly by human input, never played behind the performer's back like a black-box backing track.

Every performance exports as editable, lossless physical action sequences (`.unstrung-act`), Standard MIDI (`.mid`), or offline-rendered stereo audio (`.wav` / `.m4a` on macOS).

---

## Architecture Overview

All real-time musical state, DSP synthesis, persistence, and protocol logic live in a single Rust workspace (`crates/`). The desktop UI (`apps/desktop/web`) is pure 3D presentation and input forwarding with zero duplicated audio or theory engines.

```text
unstrung/
├── ARCHITECTURE.md               # Frozen protocol, module boundaries, engineering rules
├── NOTICE                        # Public-domain scores, CC0 3D assets, trademark disclaimers
├── config.example.toml           # Portable 13-channel configuration template
├── scripts/
│   └── setup_soundfonts.py       # 1-command open-license SF2 downloader + config generator
├── assets/
│   ├── repertoire/               # 8 public-domain / traditional multi-instrument scores
│   └── soundbanks/manifest.json  # Open-license SF2 / SFZ catalog (MIT / CC-BY / GeneralUser)
├── crates/
│   ├── unstrung-protocol/        # Domain structs, config schema, WS/HTTP DTOs, MARW v1 codec
│   ├── unstrung-theory/          # Harmony projection, Elastic Gate, Phrase-Arc Shaper, MIDI I/O, Style Fingerprints
│   ├── unstrung-audio/           # Lock-free cpal engine, SF2/SFZ/EXS24 loaders, Hall Reverb, Offline Audio Export, Mic breath/humming capture
│   ├── unstrung-conductor/       # Causal conductor FSM, two-hand kinematics, Typing-to-Music, MARW CPU inference, ActionSequence recorder
│   ├── unstrung-providers/       # Layered config loader, SQLite store, OpenAI-compatible LLM client, GPU Worker client
│   └── unstrung-server/          # Embeddable UnstrungRuntime + standalone `unstrung-engine` (WS + REST + OSC)
├── apps/desktop/
│   ├── web/                      # React 19 + Three.js 3D stage, Broadcast Mode, fixed Tonnetz view, EN/ZH i18n
│   └── src-tauri/                # Tauri v2 native desktop shell embedding `unstrung-server`
├── services/gpu-worker/          # Optional Python FastAPI worker (CUDA / MPS / CPU): humming transcription, stem separation, MARW calibration
└── firmware/pico_fsr_reference/  # Reference 250 Hz Raspberry Pi Pico + FSR continuous analog input firmware
```

---

## Bundled Public-Domain Repertoire (8 Multi-Instrument Scores)

All scores included in `assets/repertoire/` are public-domain classical or traditional folk works routed automatically to their native instrument channels (0–12):

| File | Work | Native Channels |
| :--- | :--- | :--- |
| `canon_variation.unstrung.json` | Pachelbel — Canon in D Variation | Piano (`Ch 0`) |
| `moonlight_sonata.unstrung.json` | Beethoven — Moonlight Sonata, 1st Mvt. | Piano (`Ch 0`) |
| `clair_de_lune.unstrung.json` | Debussy — Clair de Lune | Piano (`Ch 0`), Harp (`Ch 10`), Strings (`Ch 1`) |
| `gymnopedie_no1.unstrung.json` | Satie — Gymnopédie No. 1 | Piano (`Ch 0`) |
| `romance_de_amor_guitar.unstrung.json` | Traditional — Romance de Amor | Classical Guitar (`Ch 6`), Strings (`Ch 1`) |
| `fisherman_song_guzheng.unstrung.json` | Traditional Chinese — Fisherman's Song at Dusk (渔舟唱晚) | Guzheng (`Ch 3`), Flute (`Ch 8`) |
| `spring_river_pipa.unstrung.json` | Traditional Chinese — Moonlit Night on the Spring River (春江花月夜) | Pipa (`Ch 5`), Guzheng (`Ch 3`), Flute (`Ch 8`) |
| `sakura_koto_flute.unstrung.json` | Traditional Japanese — Sakura Variations | Koto (`Ch 12`), Flute (`Ch 8`), Strings (`Ch 1`) |

You can import any personal `.mid` or `.unstrung.json` score locally through the Repertoire drawer (or keep personal files inside the gitignored `assets/repertoire/local/` directory).

---

## Quick Start (Zero Commercial DAW Required)

### Prerequisites
- Rust toolchain (`1.85+`, Edition 2024)
- Node.js `20+` and `pnpm`
- Python `3.11+` (standard library only for SoundFont setup; `uv` only if running the optional GPU worker)

### 1. Download an Open-License SoundFont & Generate Local Config

```bash
# Downloads MIT-licensed MuseScore_General.sf2 (~206 MB) and writes a 13-channel ./config.local.toml
python3 scripts/setup_soundfonts.py

# Or for a compact ~30 MB download:
python3 scripts/setup_soundfonts.py --pack generaluser
```

*(Advanced users who already own local SFZ or macOS EXS24/CAF libraries can point `[[soundbanks]]` in `config.local.toml` directly to their local files.)*

### 2. Build Frontend & Run Native Engine + Web UI

```bash
cd apps/desktop/web && pnpm install && pnpm run build && cd ../../..
cargo run --release -p unstrung-server -- --web-dist ./apps/desktop/web/dist
```

Open `http://127.0.0.1:17888` in your browser.

### 3. Run Standalone Desktop App (Tauri v2)

```bash
cd apps/desktop/web && pnpm install && pnpm run build && cd ../src-tauri
cargo run --release
```

### 4. Optional: Connect an OpenAI-Compatible LLM or GPU Compute Worker
- **LLM (Optional)**: Open **Settings** in the app and point `[llm].endpoint` to Ollama (`http://127.0.0.1:11434/v1`), LM Studio (`http://127.0.0.1:1234/v1`), vLLM, or any OpenAI-compatible API. Without an LLM, Unstrung runs cleanly in strict offline mode.
- **GPU Compute Worker (Optional)**:
  ```bash
  cd services/gpu-worker
  uv venv && source .venv/bin/activate
  uv pip install -e ".[dev]"
  # Optional ML extras: uv pip install -e ".[cuda,separation,transcription]"
  unstrung-gpu-worker --host 0.0.0.0 --port 17891
  ```

---

## Engineering Status & Known Boundaries

Unstrung treats hardware, acoustic, and model limits explicitly rather than hiding them behind mocks:

| Capability | Current Status | Notes / Known Limits |
| :--- | :--- | :--- |
| Real-time 13-channel audio (`cpal` + SF2/SFZ/EXS24) | Working | Sub-5 ms latency on wired audio; zero silent fallback on missing banks |
| Multi-instrument Showcase, Free Conductor, Typing-to-Music | Working | Native per-channel routing + auto channel gains on piece load |
| Lossless `.unstrung-act` / `.mid` / Offline `.wav` (`.m4a` on macOS) | Working | Renders through the exact same sampler + stereo hall reverb chain |
| Continuous analog input (MIDI/MPE, Gamepad, Hall-Effect HID, OSC, Pico+FSR) | Working | Native Rust hardware bus + calibration parameters in config |
| Offline humming capture (5–10s) -> `torchcrepe` -> LLM storyboard | Experimental | End-to-end pipeline works, but musical arrangement remains template-bound |
| LLM multi-instrument composition beyond piano | Limited | Current LLM schema exposes 5 instruments and outputs discrete MIDI notes rather than continuous bow/breath/pitch-bend curves |
| Real-time 10 ms closed-mouth nasal onset triggering | Intentionally dropped | Closed-mouth humming lacks crisp acoustic onset transients; real-time mic input is kept strictly for continuous breath modulation |
| Singing voice synthesis / conversion (SVS / SVC) | External hook only | Requires user-supplied external SVS/SVC service endpoints |

---

## Verification Commands

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --manifest-path apps/desktop/src-tauri/Cargo.toml
cd apps/desktop/web && pnpm exec tsc --noEmit && pnpm run build
```

## License & Attribution

Dual-licensed under **MIT** ([LICENSE-MIT](./LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](./LICENSE-APACHE)), at your option.
See [NOTICE](./NOTICE) and [apps/desktop/web/public/assets/THIRD_PARTY_ASSETS.md](./apps/desktop/web/public/assets/THIRD_PARTY_ASSETS.md) for third-party CC0 assets, public-domain score notes, and trademark disclaimers.
