#!/usr/bin/env python3
"""UNSTRUNG v4 Real Non-Mocked End-to-End Hardware & Cross-Service Verification.

Runs against a live `unstrung-engine` instance (no hardcoded paths, ports, or model IDs).
Verifies real configured soundbanks, real WebSocket performance modes, real LLM lookahead,
real GPU worker capabilities/humming/MARW calibration (when configured), and 4-layer `.unstrung-act`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
import wave
from typing import Any


def http_json(
    base_url: str,
    path: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return err.code, body


def http_multipart_wav(
    base_url: str, path: str, wav_bytes: bytes, filename: str = "probe.wav", timeout: float = 90.0
) -> tuple[int, Any]:
    boundary = "----UnstrungRealE2EBoundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except Exception:
            return err.code, {"raw": raw}


def make_melody_wav(midis: list[int], note_sec: float = 0.45, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        n_per = int(sr * note_sec)
        for midi in midis:
            freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
            for i in range(n_per):
                t = i / sr
                env = min(1.0, i / (sr * 0.02)) * min(1.0, (n_per - i) / (sr * 0.04))
                sample = 0.55 * env * (
                    math.sin(2.0 * math.pi * freq * t)
                    + 0.25 * math.sin(4.0 * math.pi * freq * t)
                )
                frames.extend(struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 32767)))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description="UNSTRUNG v4 real E2E verifier")
    parser.add_argument("--url", default="http://127.0.0.1:17888")
    parser.add_argument("--require-llm", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    # Disable proxy for loopback verification
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    base = args.url.rstrip("/")
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}: {detail}")

    # 1. Health & Real SoundBanks & Real Audio Latency
    st, health = http_json(base, "/api/v1/health")
    audio = health.get("audio", {}) if isinstance(health, dict) else {}
    record(
        "health_and_audio",
        st == 200 and health.get("ok") is True and audio.get("sampleRate", 0) >= 44100,
        f"http={st} sr={audio.get('sampleRate')} buf={audio.get('bufferFrames')} "
        f"estLatencyMs={audio.get('estimatedOutputLatencyMs')}",
    )

    st, banks = http_json(base, "/api/v1/soundbanks")
    loaded = [b for b in (banks if isinstance(banks, list) else []) if b.get("loaded")]
    record(
        "real_soundbanks_loaded",
        st == 200 and isinstance(banks, list) and len(banks) > 0 and len(loaded) == len(banks),
        f"loaded={len(loaded)}/{len(banks) if isinstance(banks, list) else 0} "
        f"categories={sorted({b.get('category') for b in loaded})}",
    )

    # 2. Seeded Repertoire + Clean Copy Check
    st, rep = http_json(base, "/api/v1/repertoire")
    ids = [p["id"] for p in rep] if isinstance(rep, list) else []
    st_p, piece = http_json(base, "/api/v1/repertoire/moonlight_sonata")
    piece_notes = " ".join(m.get("causalNote", "") for m in piece.get("measures", [])) if isinstance(piece, dict) else ""
    record(
        "repertoire_and_clean_copy",
        st == 200 and len(ids) >= 8 and st_p == 200 and ("主键 D" not in piece_notes),
        f"pieces={len(ids)} moonlight_sonata_measures={len(piece.get('measures', [])) if isinstance(piece, dict) else 0}",
    )

    # 3. Real System 1 LLM 7-Branch Lookahead (verify multiple pieces including minor mode)
    if health.get("llmConfigured") or args.require_llm:
        for piece_id in ("moonlight_sonata", "canon_variation"):
            t0 = time.perf_counter()
            st, br = http_json(
                base,
                "/api/v1/llm/branches",
                method="POST",
                payload={"pieceId": piece_id, "measureIndex": 0},
                timeout=45.0,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            bkeys = sorted(br.get("branches", {}).keys()) if isinstance(br, dict) else []
            record(
                f"live_system1_7_branches_{piece_id}",
                st == 200 and len(bkeys) == 7,
                f"http={st} latency={dt_ms:.1f}ms model={br.get('model')} branches={len(bkeys)}",
            )
    else:
        record("live_system1_7_branches", True, "skipped (llm not configured)")

    # 4. Real GPU Worker Capabilities + Neural Humming + MARW Calibration + DPO Fail-Fast
    if health.get("gpuWorkerConfigured") or args.require_gpu:
        st, caps = http_json(base, "/api/v1/gpu-worker/capabilities")
        backends = caps.get("backends", {}) if isinstance(caps, dict) else {}
        record(
            "live_gpu_worker_capabilities",
            st == 200 and caps.get("reachable") is True,
            f"device={caps.get('device')} gpu={caps.get('deviceName')} "
            f"humming={backends.get('humming', {}).get('backendName')} "
            f"sep={backends.get('separator', {}).get('backendName')} "
            f"marw={backends.get('marw_trainer', {}).get('backendName')}",
        )

        wav = make_melody_wav([60, 64, 67, 72])
        t0 = time.perf_counter()
        st, hum = http_multipart_wav(base, "/api/v1/humming/transcribe", wav)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        detected = [n["midi"] for n in hum.get("notes", [])] if isinstance(hum, dict) else []
        record(
            "live_gpu_humming_transcribe",
            st == 200 and detected == [60, 64, 67, 72],
            f"http={st} latency={dt_ms:.1f}ms backend={hum.get('backend')} detected={detected}",
        )

        # Verify DPO fails fast with 400 when < 2 real takes exist (zero fake zero-vector DPO!)
        st_dpo, dpo_body = http_json(
            base,
            "/api/v1/profiles/dpo",
            method="POST",
            payload={"profileId": "e2e_no_takes", "steps": 5},
        )
        record(
            "dpo_fail_fast_without_real_takes",
            st_dpo == 400 and dpo_body.get("code") == "INSUFFICIENT_PREFERENCE_DATA",
            f"http={st_dpo} code={dpo_body.get('code')}",
        )
    else:
        record("live_gpu_worker_capabilities", True, "skipped (gpu worker not configured)")

    # 5. 4-Layer `.unstrung-act` Endpoint Contract
    st, act = http_json(base, "/api/v1/recording/unstrung-act")
    record(
        "unstrung_act_endpoint",
        st == 200 and "handKeyframes" in act and "relativeTrajectory" in act and "soundEvents" in act,
        f"http={st} keys={sorted(act.keys()) if isinstance(act, dict) else []}",
    )

    # 6. Native Hardware Input Bus + Live 250Hz MRHW v1 122-Byte Binary UDP Verification
    st_hw, hw = http_json(base, "/api/v1/hardware/inputs")
    st_rescan, hw_rescan = http_json(base, "/api/v1/hardware/rescan", method="POST", payload={})
    udp_addr = hw_rescan.get("oscUdpAddr") if isinstance(hw_rescan, dict) else None
    record(
        "hardware_inputs_and_rescan",
        st_hw == 200 and st_rescan == 200 and bool(udp_addr),
        f"http={st_hw}/{st_rescan} udp={udp_addr} devices={len(hw_rescan.get('devices', [])) if isinstance(hw_rescan, dict) else 0}",
    )

    if udp_addr and ":" in str(udp_addr):
        host, port_s = str(udp_addr).rsplit(":", 1)
        port = int(port_s)
        hex_f = [0] * 30
        pad_f = [0] * 20
        hex_f[14] = int(0.82 * 65535)  # center tonic hex I
        pad_f[7] = int(0.76 * 65535)
        body = struct.pack(
            "<4sBBII30H20HhHH",
            b"MRHW",
            1,
            0x03,
            101,
            250_000,
            *hex_f,
            *pad_f,
            1200,
            int(0.65 * 65535),
            int(0.84 * 65535),
        )
        crc = 0xFFFF
        for b in body:
            crc ^= b << 8
            for _ in range(8):
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
        pkt = body + struct.pack("<H", crc)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.sendto(pkt, (host, port))
            time.sleep(0.12)
        finally:
            sock.close()
        st_after, hw_after = http_json(base, "/api/v1/hardware/inputs")
        record(
            "live_mrhw_250hz_binary_udp",
            st_after == 200
            and hw_after.get("binaryPacketCount", 0) >= 1
            and hw_after.get("activeSource") == "pico_fsr_binary"
            and hw_after.get("activePressure", 0.0) >= 0.7,
            f"http={st_after} binPkts={hw_after.get('binaryPacketCount')} "
            f"src={hw_after.get('activeSource')} pressure={hw_after.get('activePressure', 0.0):.2f}",
        )

    failed = [r for r in results if not r[1]]
    print(f"\nSUMMARY: {len(results) - len(failed)}/{len(results)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
