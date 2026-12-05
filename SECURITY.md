# Security & Privacy Policy

Unstrung runs **locally by default**:
- Audio synthesis, conducting state machines, MIDI/action recording, and SQLite storage execute entirely on your own machine with zero telemetry, zero analytics, and zero required cloud calls.
- External network calls happen **only** when you explicitly configure `[llm].endpoint` or `[gpu_worker].endpoint` in your local configuration file (or run `scripts/setup_soundfonts.py` to fetch open-license SoundFonts).
- API keys stored via Settings are never printed in logs or returned in plaintext by `GET /api/v1/config` (redacted as `***REDACTED***`). Prefer passing secrets via environment variables (`UNSTRUNG_LLM_API_KEY`, `UNSTRUNG_GPU_WORKER_KEY`) rather than committing them to files.
- Never commit `config.local.toml`, `.env`, `data/`, or personal copyrighted scores to a public fork.

## Reporting a Vulnerability

If you find a security issue (such as unsafe parser behavior on malformed MIDI/SF2/SFZ/EXS24 files or unintended server binding/exposure), please open a private security advisory on GitHub rather than a public issue.
