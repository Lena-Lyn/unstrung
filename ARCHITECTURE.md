# Unstrung (无弦) Architecture & Frozen Wire Contract

## 1. Engineering Commandments (Non-Negotiable Across All Modules)

1. **Zero Hardcoding**:
   - Production source code (`crates/`, `apps/`, `services/`) MUST NOT contain absolute local filesystem paths, private hostnames, private ports, personal hardware identifiers, or hardcoded proprietary model IDs.
   - All runtime resources (soundbanks, audio devices, LLM endpoint/model/apiKey, GPU worker endpoint, locale, storage paths) are loaded strictly through layered configuration:
     1. Neutral portable defaults
     2. User config (`<os_config_dir>/unstrung/config.toml` or `UNSTRUNG_CONFIG`)
     3. Optional local dev override (`config.local.toml`, `.gitignore`d)
     4. Explicit environment variable overrides (`UNSTRUNG_*`)
2. **Single Source of Truth (SSOT)**:
   - All musical state machines, phrase elastic quantization, velocity phrase-arc shaping, dual-hand anti-mispress kinematics, causal zero-input hard gate, MARW v1 inference, audio synthesis, action-sequence recording/replay, and SQLite persistence live exclusively in Rust (`crates/`).
   - Frontend (`apps/desktop/web`) is pure presentation, 3D rendering, user input forwarding, and configuration UI. ZERO duplicate audio synthesizers, ZERO duplicate conductor/theory engines, ZERO repertoire songs hardcoded in `.ts`.
3. **Fail-Fast, Zero Silent Fallbacks, Zero Production Mocks**:
   - Missing or unreadable soundbank -> return typed `SoundBankError`; NEVER drop silently to system DLS or oscillator beeps.
   - Missing, offline, or schema-invalid LLM / GPU worker -> return typed `ProviderError`; NEVER silently substitute rule-based outputs pretending to be AI. Pure offline deterministic harmony/arrangement is an explicit selectable mode (`LlmMode::Disabled` / explicit offline action), never a hidden substitute.
   - ZERO mock/stub/placeholder data in production code. Test doubles live strictly inside `#[cfg(test)]` or `tests/`.
   - Defensive validation lives ONLY at external system boundaries (config loading, JSON/WS/HTTP deserialization, MIDI/SF2/SFZ/EXS24/MARW binary parsing, final audio sample safety clamp `[-1.0, 1.0]`).

---

## 2. Workspace Ownership Matrix (Zero Overlap)

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| Protocol & Config | `crates/unstrung-protocol` | Pure domain structs, enums, config schema, WS/HTTP DTOs, MARW v1 header/dims, Error codes |
| Theory & Style | `crates/unstrung-theory` | Harmony projection, `.mid` parser/writer, Phrase Elastic Gate, Phrase-Arc Velocity Shaper, Symbolic MIDI Style Fingerprint extractor |
| Audio Engine | `crates/unstrung-audio` | Cross-platform `cpal` real-time lock-free audio engine, `SoundBank` trait (SF2 + SFZ + config-driven EXS24+CAF), 5+ channel mixer, Mic continuous breath/vibrato tracker + 4–16s Humming WAV Recorder |
| Conductor Core | `crates/unstrung-conductor` | Causal Conductor Core (Zero-Input Hard Gate, Dynamic Two-Hand Kinematics, Phrase Flow & Elastic Stepping, Typing-to-Music v4, MARW v1 pure-Rust CPU inference, Lossless ActionSequence Recorder/Replayer, Hardware Input Bus) |
| Providers & Store | `crates/unstrung-providers` | Layered config loader, SQLite Repertoire/Style/Analysis/Snapshot Store, OpenAI-compatible `LlmProvider` (System 1 branches, text-compose, Song Deep Breakdown Coach, Humming-to-Storyboard Director), `GpuWorkerClient` |
| Runtime & Server | `crates/unstrung-server` | Embeddable `UnstrungRuntime` + standalone `unstrung-engine` binary (`axum` WS `/ws` + REST `/api/v1/*` + OSC/MIDI controller listener) |
| Desktop & Web UI | `apps/desktop/src-tauri`, `apps/desktop/web` | Tauri v2 cross-platform desktop app embedding `UnstrungRuntime` + React 19 / Three.js 4K 240Hz Concert Grand Piano 3D Stage, 4K Broadcast Mode, fixed Tonnetz view, Bilingual `zh-CN`/`en-US` i18n, all Product Drawers |
| Optional GPU Worker | `services/gpu-worker` | Standalone Python FastAPI compute service (deployable on any CUDA/MPS/CPU host): `/v1/capabilities`, `/v1/humming/transcribe`, `/v1/audio/separate-and-transcribe`, `/v1/vocal/synthesize`, `/v1/personal/calibrate`, `/v1/personal/dpo` |

---

## 3. Canonical HTTP & WebSocket API Contract (`unstrung-server`)

Default bind address: `127.0.0.1:17888` (configurable via `server.bind_addr` / `UNSTRUNG_BIND_ADDR`).

### WebSocket: `GET /ws`
- **Client -> Server (`WsClientMessage`, tagged `type`)**:
  - `ping`
  - `raw_key_event` (`action`, `code`, `timestamp_ms`, `key_kind`, `dwell_ms`)
  - `raw_mouse_baton` (`dx`, `dy`, `x_norm`, `y_norm`, `wheel_delta`, `left_down`, `right_down`)
  - `raw_gamepad_state` (`lt`, `rt`, `lsx`, `lsy`, `rsx`, `rsy`, `buttons`)
  - `direct_note` (`channel`, `midi`, `velocity`, `is_note_on`) — for direct piano/Tonnetz key click
  - `pitch_bend` (`channel`, `value`)
  - `set_conductor_config` (`ConductorConfig`)
  - `set_instrument_blend` (`InstrumentBlend`)
  - `set_active_branch` (`branch`, `vamp_hold`)
  - `select_piece` (`piece_id`)
  - `transport` (`action`: `play | pause | reset | seek_measure`, `measure_index?`)
  - `action_record` (`action`: `start | stop | replay | clear`)
  - `humming_capture` (`action`: `start | stop | discard`)
  - `update_branch_cache` (`piece_id`, `measure_index`, `branches`)
  - `append_composed_measures` (`piece_id`, `measures`, `recommended_branch`, `instrument_blend`, `mood_label`)

- **Server -> Client (`WsServerMessage`, tagged `type`)**:
  - `hello` (`version`, `capabilities`, `locale`, `active_piece_id`)
  - `status` (`AudioEngineStatus`, `provider_status`, `soundbank_errors`)
  - `telemetry` (`ConductorTelemetry` at 30–60 Hz when active)
  - `action_event` (`ActionEvent` emitted on every physical note-on/note-off for zero-lag 3D key/hammer sync)
  - `humming_status` (`recording`, `duration_sec`, `rms`, `pitch_hz`, `capture_id?`)
  - `error` (`code`, `message`, `detail?`)

### REST API (`/api/v1/*`)
- **System & Config**:
  - `GET /api/v1/health`
  - `GET /api/v1/config` (redacts secrets)
  - `PUT /api/v1/config` (validates, saves, hot-reloads providers/soundbanks/audio)
  - `GET /api/v1/audio/devices`
  - `POST /api/v1/audio/device`
  - `GET /api/v1/soundbanks`
  - `POST /api/v1/soundbanks/reload`
- **Repertoire & Multi-Track Projects (SQLite)**:
  - `GET /api/v1/repertoire` (query: `q`, `tag`, `difficulty`, `key`, `favorite`, `source`)
  - `GET /api/v1/repertoire/{id}`
  - `POST /api/v1/repertoire` (create/import `ConcertPiece` JSON)
  - `POST /api/v1/repertoire/import-midi` (upload `.mid` bytes -> parsed `ConcertPiece`)
  - `PATCH /api/v1/repertoire/{id}` (rename, tags, favorite, difficulty, notes)
  - `DELETE /api/v1/repertoire/{id}`
  - `GET /api/v1/repertoire/{id}/versions` & `POST /api/v1/repertoire/{id}/versions`
  - `GET /api/v1/repertoire/{id}/analysis` & `POST /api/v1/repertoire/{id}/analysis` (LLM Deep Song Breakdown & Coaching)
- **Action Sequences & Recordings**:
  - `GET /api/v1/recording` (current recorded lossless `ActionSequence`)
  - `GET /api/v1/recording/export-midi` (downloads `.mid`)
  - `POST /api/v1/recording/import` (loads `.unstrung-action.json` for faithful replay)
- **System 1 LLM & Storyboard Composition**:
  - `POST /api/v1/llm/probe` (probes configured OpenAI-compatible endpoint & returns available models)
  - `POST /api/v1/llm/branches` (7-branch lookahead)
  - `POST /api/v1/llm/text-compose` (real-time typing text composition)
  - `POST /api/v1/humming/transcribe` (transcribes latest captured humming WAV or uploaded WAV via configured GPU worker)
  - `POST /api/v1/storyboard/generate` (humming melody + prompt + optional `style_id` -> multi-section multi-instrument `ConcertPiece` + `StoryboardPlan`)
- **Audio Separation, Style Learning & Vocal Studio**:
  - `GET /api/v1/gpu-worker/capabilities`
  - `POST /api/v1/audio/import-separate` (uploads audio -> GPU worker stem separation & high-res transcription -> saves multi-track `ConcertPiece` + `ActionSequence`)
  - `GET /api/v1/styles`, `POST /api/v1/styles/learn-midi` (uploads 1+ `.mid` files -> extracts & stores `StyleFingerprint`), `DELETE /api/v1/styles/{id}`
  - `POST /api/v1/vocal/synthesize` (proxies `svs` / `svc` / `audio_reference` strictly tagged by mode)
- **Personal Residual Weights (`MARW` v1)**:
  - `GET /api/v1/profiles`
  - `POST /api/v1/profiles/calibrate`
  - `POST /api/v1/profiles/dpo`
  - `POST /api/v1/profiles/rollback`

---

## 4. GPU Worker HTTP Contract (`services/gpu-worker`)

- `GET /v1/capabilities` -> `{ ok, device, device_name, backends: { humming, separator, piano_transcription, vocal_svs, vocal_svc, audio_reference, marw_trainer } }`
- `POST /v1/humming/transcribe` -> multipart audio WAV -> `{ ok, backend, duration_sec, estimated_bpm, key_tonic_pc, is_minor, notes: [...], tempo_curve: [...], pitch_contour: [...] }`
- `POST /v1/audio/separate-and-transcribe` -> multipart audio -> `{ ok, backend, duration_sec, estimated_bpm, stems: [...], action_sequence: {...}, piece: {...} }`
- `POST /v1/vocal/synthesize` -> JSON/multipart `{ mode: "svs"|"svc"|"audio_reference", ... }` -> `{ ok, mode, backend, sample_rate, audio_base64, format, is_symbolic_aligned }`
- `POST /v1/personal/calibrate` -> JSON `{ profile_id, frames, ref_residual, steps }` -> `{ ok, backend, train_sec, snapshot_version, marw_base64, metrics }`
- `POST /v1/personal/dpo` -> JSON `{ profile_id, preferred, rejected, base_marw_base64, steps }` -> `{ ok, backend, update_sec, snapshot_version, marw_base64, metrics }`
