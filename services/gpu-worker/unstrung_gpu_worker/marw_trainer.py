"""
MARW v1 Personal Residual Adapter Trainer (MLX / PyTorch CUDA-MPS-CPU / Vectorized NumPy CPU).

Architecture & Binary Layout (exact match with crates/unstrung-protocol/src/marw.rs):
  - Input u[B, L, 48]: u[0..35] human kinematics/vocal/analog, u[36..48] song state s(phi)
  - Hard Zero-Input Gate: active = clip(max(|u[0..35]|), 0, 1)
  - Frozen Orthogonal Input Projection: h = silu(u @ W_in.T + b_in), W_in [64, 48]
  - 3-layer Causal Dilated Conv1D TCN (dilations=[1, 2, 4], k=3, hidden=64):
      * Frozen base weights W_base[l] [64, 3, 64] (taps [t-2d, t-d, t])
      * Trainable LoRA (rank=12, alpha=12.0) merged into W_conv[l] [64, 3, 64]
      * Trainable FiLM (12 -> 128) producing gamma, beta on conv_out + residual skip
  - Trainable Output Head: Linear(64 -> 8) + tanh + userGainCurve[8] + userBias[8]
  - Exact MARW v1 binary: 32-byte header (<4s7I) + 45,720 little-endian float32s = 182,912 bytes.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .capabilities import _has_module, detect_marw_backend_name, resolve_device
from .config import WorkerConfig
from .errors import WorkerError

logger = logging.getLogger(__name__)

MARW_MAGIC = b"MARW"
MARW_VERSION = 1
MARW_HEADER_BYTES = 32
INPUT_DIM = 48
HIDDEN_DIM = 64
OUTPUT_DIM = 8
STATE_DIM = 12
HUMAN_DIM = 36
NUM_LAYERS = 3
KERNEL_SIZE = 3
DILATIONS = (1, 2, 4)
LORA_RANK = 12
LORA_ALPHA = 12.0

MARW_TOTAL_FLOATS = (
    HIDDEN_DIM * INPUT_DIM
    + HIDDEN_DIM
    + NUM_LAYERS
    * (
        HIDDEN_DIM * KERNEL_SIZE * HIDDEN_DIM
        + HIDDEN_DIM
        + (2 * HIDDEN_DIM) * STATE_DIM
        + (2 * HIDDEN_DIM)
    )
    + OUTPUT_DIM * HIDDEN_DIM
    + OUTPUT_DIM
    + OUTPUT_DIM
    + OUTPUT_DIM
)  # 45,720 floats
MARW_TOTAL_BYTES = MARW_HEADER_BYTES + MARW_TOTAL_FLOATS * 4  # 182,912 bytes

CAL_BATCH = 16
CAL_LEN = 160
DPO_LEN = 160
ALPHA_MIN_JACOBIAN = 0.15
TRUST_REGION_DELTA = 0.015
LAG_FRAMES = (-20, -16, -12, -8, -4, 0, 4, 8, 12, 16, 20)
MAX_SNAPSHOTS = 30
MAX_REPLAY_BYTES = 20 * 1024 * 1024


# ---------------------------------------------------------------------------
# Binary MARW v1 Serialization / Deserialization (Bit-Exact w/ Rust marw.rs)
# ---------------------------------------------------------------------------


def pack_marw_bytes(tensors: dict[str, Any], snapshot_version: int) -> bytes:
    """Serialize merged float32 tensors into exact 182,912-byte MARW v1 binary."""
    header = struct.pack(
        "<4s7I",
        MARW_MAGIC,
        MARW_VERSION,
        INPUT_DIM,
        HIDDEN_DIM,
        OUTPUT_DIM,
        NUM_LAYERS,
        KERNEL_SIZE,
        int(snapshot_version),
    )

    chunks = [
        np.ascontiguousarray(tensors["W_in"], dtype="<f4").tobytes(order="C"),
        np.ascontiguousarray(tensors["b_in"], dtype="<f4").tobytes(order="C"),
    ]
    for layer_idx in range(NUM_LAYERS):
        chunks.extend(
            [
                np.ascontiguousarray(tensors["W_conv"][layer_idx], dtype="<f4").tobytes(order="C"),
                np.ascontiguousarray(tensors["b_conv"][layer_idx], dtype="<f4").tobytes(order="C"),
                np.ascontiguousarray(tensors["W_film"][layer_idx], dtype="<f4").tobytes(order="C"),
                np.ascontiguousarray(tensors["b_film"][layer_idx], dtype="<f4").tobytes(order="C"),
            ]
        )
    chunks.extend(
        [
            np.ascontiguousarray(tensors["W_out"], dtype="<f4").tobytes(order="C"),
            np.ascontiguousarray(tensors["b_out"], dtype="<f4").tobytes(order="C"),
            np.ascontiguousarray(tensors["userGainCurve"], dtype="<f4").tobytes(order="C"),
            np.ascontiguousarray(tensors["userBias"], dtype="<f4").tobytes(order="C"),
        ]
    )

    blob = header + b"".join(chunks)
    if len(blob) != MARW_TOTAL_BYTES:
        raise ValueError(f"MARW byte length mismatch: got {len(blob)}, expected {MARW_TOTAL_BYTES}")
    return blob


def unpack_marw_bytes(blob: bytes) -> tuple[int, dict[str, Any]]:
    """Decode and validate a 182,912-byte MARW v1 binary into numpy float32 tensors."""
    if len(blob) != MARW_TOTAL_BYTES:
        raise WorkerError(
            400,
            "INVALID_MARW_BINARY",
            f"Expected {MARW_TOTAL_BYTES} bytes for MARW v1 binary, got {len(blob)}.",
        )
    magic, ver, in_dim, hid_dim, out_dim, n_layers, k_size, snap_ver = struct.unpack_from(
        "<4s7I", blob, 0
    )
    if (
        magic != MARW_MAGIC
        or ver != MARW_VERSION
        or in_dim != INPUT_DIM
        or hid_dim != HIDDEN_DIM
        or out_dim != OUTPUT_DIM
        or n_layers != NUM_LAYERS
        or k_size != KERNEL_SIZE
    ):
        raise WorkerError(
            400,
            "INVALID_MARW_HEADER",
            "Incompatible MARW v1 header or dimensions.",
        )

    floats = np.frombuffer(blob[MARW_HEADER_BYTES:], dtype="<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(floats)):
        raise WorkerError(400, "INVALID_MARW_WEIGHTS", "Non-finite float detected in MARW binary.")

    cursor = 0

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal cursor
        count = int(np.prod(shape))
        arr = floats[cursor : cursor + count].reshape(shape).copy()
        cursor += count
        return arr

    w_in = take((HIDDEN_DIM, INPUT_DIM))
    b_in = take((HIDDEN_DIM,))
    w_conv, b_conv, w_film, b_film = [], [], [], []
    for _ in range(NUM_LAYERS):
        w_conv.append(take((HIDDEN_DIM, KERNEL_SIZE, HIDDEN_DIM)))
        b_conv.append(take((HIDDEN_DIM,)))
        w_film.append(take((2 * HIDDEN_DIM, STATE_DIM)))
        b_film.append(take((2 * HIDDEN_DIM,)))
    w_out = take((OUTPUT_DIM, HIDDEN_DIM))
    b_out = take((OUTPUT_DIM,))
    gain_curve = take((OUTPUT_DIM,))
    user_bias = np.clip(take((OUTPUT_DIM,)), -0.25, 0.25)

    return int(snap_ver), {
        "W_in": w_in,
        "b_in": b_in,
        "W_conv": w_conv,
        "b_conv": b_conv,
        "W_film": w_film,
        "b_film": b_film,
        "W_out": w_out,
        "b_out": b_out,
        "userGainCurve": gain_curve,
        "userBias": user_bias,
    }


# ---------------------------------------------------------------------------
# Weight Initialization & Dataset Helpers
# ---------------------------------------------------------------------------


def _orthogonal_np(rows: int, cols: int, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    a = rng.standard_normal((rows, cols), dtype=np.float32)
    if rows < cols:
        a = a.T
    q, r = np.linalg.qr(a, mode="reduced")
    d = np.diag(r)
    ph = np.where(d >= 0, 1.0, -1.0).astype(np.float32)
    q = q * ph
    if rows < cols:
        q = q.T
    return (q * scale).astype(np.float32)


def create_frozen_base_np(seed: int = 20261122) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base: dict[str, np.ndarray] = {
        "W_in": _orthogonal_np(HIDDEN_DIM, INPUT_DIM, rng, scale=1.0),
        "b_in": np.zeros((HIDDEN_DIM,), dtype=np.float32),
    }
    for layer_idx in range(NUM_LAYERS):
        w_t2 = _orthogonal_np(HIDDEN_DIM, HIDDEN_DIM, rng, scale=0.32)
        w_t1 = _orthogonal_np(HIDDEN_DIM, HIDDEN_DIM, rng, scale=0.18)
        w_t0 = _orthogonal_np(HIDDEN_DIM, HIDDEN_DIM, rng, scale=0.10)
        # Canonical MARW layout: [out_ch=64, k_offset=3, in_ch=64]
        base[f"W_base_{layer_idx}"] = np.stack([w_t0, w_t1, w_t2], axis=1).astype(np.float32)
    return base


def create_initial_trainable_np(seed: int = 20261123) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    params: dict[str, np.ndarray] = {}
    std_a = 1.0 / math.sqrt(KERNEL_SIZE * HIDDEN_DIM)
    for layer_idx in range(NUM_LAYERS):
        params[f"lora_A_{layer_idx}"] = rng.normal(
            0.0, std_a, size=(LORA_RANK, KERNEL_SIZE * HIDDEN_DIM)
        ).astype(np.float32)
        params[f"lora_B_{layer_idx}"] = np.zeros((HIDDEN_DIM, LORA_RANK), dtype=np.float32)
        params[f"b_conv_{layer_idx}"] = np.zeros((HIDDEN_DIM,), dtype=np.float32)
        params[f"W_film_{layer_idx}"] = rng.normal(
            0.0, 0.02, size=(2 * HIDDEN_DIM, STATE_DIM)
        ).astype(np.float32)
        params[f"b_film_{layer_idx}"] = np.zeros((2 * HIDDEN_DIM,), dtype=np.float32)

    params["W_out"] = _orthogonal_np(OUTPUT_DIM, HIDDEN_DIM, rng, scale=0.35)
    params["b_out"] = np.zeros((OUTPUT_DIM,), dtype=np.float32)
    params["gain_logit"] = np.full((OUTPUT_DIM,), -0.69314718, dtype=np.float32)
    params["bias_raw"] = np.zeros((OUTPUT_DIM,), dtype=np.float32)
    return params


def base_and_params_from_marw_bytes(blob: bytes) -> tuple[int, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reconstruct frozen base + trainable LoRA/FiLM/Head preserving bit-exact step-0 output."""
    snap_ver, tensors = unpack_marw_bytes(blob)
    base: dict[str, np.ndarray] = {
        "W_in": tensors["W_in"],
        "b_in": tensors["b_in"],
    }
    params = create_initial_trainable_np()
    for layer_idx in range(NUM_LAYERS):
        base[f"W_base_{layer_idx}"] = tensors["W_conv"][layer_idx]
        # lora_B stays zero so initial W_eff == W_conv exactly while lora_A enables rank-12 updates
        params[f"lora_B_{layer_idx}"] = np.zeros((HIDDEN_DIM, LORA_RANK), dtype=np.float32)
        params[f"b_conv_{layer_idx}"] = tensors["b_conv"][layer_idx]
        params[f"W_film_{layer_idx}"] = tensors["W_film"][layer_idx]
        params[f"b_film_{layer_idx}"] = tensors["b_film"][layer_idx]

    params["W_out"] = tensors["W_out"]
    params["b_out"] = tensors["b_out"]

    g_clamped = np.clip(tensors["userGainCurve"], 0.2501, 2.4999)
    p = (g_clamped - 0.25) / 2.25
    params["gain_logit"] = np.log(p / (1.0 - p)).astype(np.float32)

    b_clamped = np.clip(tensors["userBias"], -0.2499, 0.2499)
    params["bias_raw"] = np.arctanh(b_clamped / 0.25).astype(np.float32)
    return snap_ver, base, params


def merge_params_np(base: dict[str, np.ndarray], params: dict[str, np.ndarray]) -> dict[str, Any]:
    """Merge LoRA deltas into canonical [64, 3, 64] W_conv tensors."""
    lora_scale = LORA_ALPHA / float(LORA_RANK)
    w_convs, b_convs, w_films, b_films = [], [], [], []
    for layer_idx in range(NUM_LAYERS):
        delta = (params[f"lora_B_{layer_idx}"] @ params[f"lora_A_{layer_idx}"]).reshape(
            HIDDEN_DIM, KERNEL_SIZE, HIDDEN_DIM
        )
        w_convs.append((base[f"W_base_{layer_idx}"] + lora_scale * delta).astype(np.float32))
        b_convs.append(params[f"b_conv_{layer_idx}"].astype(np.float32))
        w_films.append(params[f"W_film_{layer_idx}"].astype(np.float32))
        b_films.append(params[f"b_film_{layer_idx}"].astype(np.float32))

    gain = (0.25 + 2.25 / (1.0 + np.exp(-np.clip(params["gain_logit"], -20.0, 20.0)))).astype(
        np.float32
    )
    bias = (0.25 * np.tanh(params["bias_raw"])).astype(np.float32)
    return {
        "W_in": base["W_in"].astype(np.float32),
        "b_in": base["b_in"].astype(np.float32),
        "W_conv": w_convs,
        "b_conv": b_convs,
        "W_film": w_films,
        "b_film": b_films,
        "W_out": params["W_out"].astype(np.float32),
        "b_out": params["b_out"].astype(np.float32),
        "userGainCurve": gain,
        "userBias": bias,
    }


def _prepare_frames_array(
    frames: Any,
    song_states: Any | None = None,
) -> np.ndarray:
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2:
        raise WorkerError(400, "INVALID_FRAMES", f"frames must be 2D, got shape {arr.shape}")

    st: np.ndarray | None = None
    if song_states is not None:
        st_raw = np.asarray(song_states, dtype=np.float32)
        if st_raw.size > 0:
            if st_raw.ndim != 2 or st_raw.shape[1] != STATE_DIM or st_raw.shape[0] not in (1, arr.shape[0]):
                raise WorkerError(
                    400,
                    "INVALID_SONG_STATES",
                    f"songStates must have shape [1, 12] or [{arr.shape[0]}, 12], got {st_raw.shape}",
                )
            st = np.broadcast_to(st_raw, (arr.shape[0], STATE_DIM)).copy()

    if arr.shape[1] == HUMAN_DIM:
        if st is None:
            st = np.zeros((arr.shape[0], STATE_DIM), dtype=np.float32)
        arr = np.concatenate([arr, st], axis=1)
    elif arr.shape[1] == INPUT_DIM:
        if st is not None:
            arr = arr.copy()
            arr[:, HUMAN_DIM:INPUT_DIM] = st
    else:
        raise WorkerError(
            400, "INVALID_FRAMES", f"frames must have 48 (or 36+songStates) cols, got {arr.shape[1]}"
        )
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _prepare_window_dataset(
    frames: np.ndarray,
    ref_residual: np.ndarray,
    win_len: int = CAL_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(frames, dtype=np.float32)
    y = np.asarray(ref_residual, dtype=np.float32)
    if y.ndim != 2 or y.shape[1] != OUTPUT_DIM:
        raise WorkerError(400, "INVALID_RESIDUAL", f"refResidual must have shape [T, 8], got {y.shape}")
    t_len = min(x.shape[0], y.shape[0])
    if t_len == 0:
        raise WorkerError(400, "EMPTY_FRAMES", "No frames provided for calibration.")
    x = np.nan_to_num(x[:t_len], nan=0.0, posinf=1.0, neginf=-1.0)
    y = np.clip(np.nan_to_num(y[:t_len], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)

    if t_len < win_len:
        reps = math.ceil(win_len / t_len)
        x = np.tile(x, (reps, 1))[:win_len]
        y = np.tile(y, (reps, 1))[:win_len]
        return x[None, :, :], y[None, :, :]

    stride = max(16, (t_len - win_len) // 48)
    starts = list(range(0, t_len - win_len + 1, stride))
    if starts[-1] != t_len - win_len:
        starts.append(t_len - win_len)

    xs = np.stack([x[s : s + win_len] for s in starts], axis=0)
    ys = np.stack([y[s : s + win_len] for s in starts], axis=0)
    activity = np.mean(np.max(np.abs(xs[:, :, 0:HUMAN_DIM]), axis=-1), axis=-1)
    active_idx = np.where(activity > 1e-3)[0]
    if len(active_idx) >= 4:
        xs = xs[active_idx]
        ys = ys[active_idx]
    return xs.astype(np.float32), ys.astype(np.float32)


def _pad_or_sample_trajectory(
    frames: np.ndarray,
    output: np.ndarray,
    target_len: int = DPO_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = _prepare_frames_array(frames)
    y = np.clip(np.nan_to_num(np.asarray(output, dtype=np.float32), nan=0.0), -1.0, 1.0)
    if y.ndim != 2 or y.shape[1] != OUTPUT_DIM:
        raise WorkerError(400, "INVALID_TRAJECTORY", f"trajectory output must be [T, 8], got {y.shape}")
    t = min(len(x), len(y))
    if t == 0:
        raise WorkerError(400, "EMPTY_TRAJECTORY", "Empty DPO trajectory.")
    x, y = x[:t], y[:t]

    if t >= target_len:
        energy = np.max(np.abs(x[:, 0:HUMAN_DIM]), axis=-1)
        best_start = int(np.argmax(np.convolve(energy, np.ones(target_len), mode="valid")))
        return (
            x[best_start : best_start + target_len],
            y[best_start : best_start + target_len],
            np.ones((target_len, 1), dtype=np.float32),
        )

    out_x = np.zeros((target_len, INPUT_DIM), dtype=np.float32)
    out_y = np.zeros((target_len, OUTPUT_DIM), dtype=np.float32)
    mask = np.zeros((target_len, 1), dtype=np.float32)
    out_x[:t] = x
    out_y[:t] = y
    mask[:t] = 1.0
    return out_x, out_y, mask


# ---------------------------------------------------------------------------
# Vectorized NumPy Engine (Exact Forward + Analytical Backprop + AdamW)
# ---------------------------------------------------------------------------


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def compute_active_gate_np(u: np.ndarray) -> np.ndarray:
    key_act = np.clip(np.max(np.abs(u[..., 0:16]), axis=-1, keepdims=True), 0.0, 1.0)
    voc_act = np.clip(np.max(np.abs(u[..., 16:28]), axis=-1, keepdims=True), 0.0, 1.0)
    ana_act = np.clip(np.max(np.abs(u[..., 28:36]), axis=-1, keepdims=True), 0.0, 1.0)
    return np.maximum(key_act, np.maximum(voc_act, ana_act))


def forward_marw_np(
    base: dict[str, np.ndarray],
    params: dict[str, np.ndarray],
    u: np.ndarray,
    return_cache: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Exact MARW v1 causal dilated TCN forward pass in pure vectorized NumPy."""
    u = np.asarray(u, dtype=np.float32)
    active = compute_active_gate_np(u)
    s = u[:, :, HUMAN_DIM:INPUT_DIM]

    h0_pre = u @ base["W_in"].T + base["b_in"]
    h = h0_pre * _sigmoid_np(h0_pre)

    lora_scale = LORA_ALPHA / float(LORA_RANK)
    layer_caches: list[dict[str, Any]] = []

    for layer_idx, d in enumerate(DILATIONS):
        h_in = h
        ba = (params[f"lora_B_{layer_idx}"] @ params[f"lora_A_{layer_idx}"]).reshape(
            HIDDEN_DIM, KERNEL_SIZE, HIDDEN_DIM
        )
        w_eff = base[f"W_base_{layer_idx}"] + lora_scale * ba
        w_k0 = w_eff[:, 0, :]
        w_k1 = w_eff[:, 1, :]
        w_k2 = w_eff[:, 2, :]

        h_t2d = np.zeros_like(h_in)
        h_td = np.zeros_like(h_in)
        if h_in.shape[1] > 2 * d:
            h_t2d[:, 2 * d :, :] = h_in[:, : -2 * d, :]
        if h_in.shape[1] > d:
            h_td[:, d:, :] = h_in[:, :-d, :]

        conv_out = (
            h_t2d @ w_k0.T
            + h_td @ w_k1.T
            + h_in @ w_k2.T
            + params[f"b_conv_{layer_idx}"]
        )

        film = s @ params[f"W_film_{layer_idx}"].T + params[f"b_film_{layer_idx}"]
        gamma = film[:, :, :HIDDEN_DIM]
        beta = film[:, :, HIDDEN_DIM:]
        mod = (1.0 + gamma) * conv_out + beta
        sig_m = _sigmoid_np(mod)
        h = h_in + mod * sig_m

        if return_cache:
            layer_caches.append(
                {
                    "d": d,
                    "w_k0": w_k0,
                    "w_k1": w_k1,
                    "w_k2": w_k2,
                    "h_t2d": h_t2d,
                    "h_td": h_td,
                    "h_t": h_in,
                    "conv_out": conv_out,
                    "gamma": gamma,
                    "mod": mod,
                    "sig_m": sig_m,
                }
            )

    z_out = h @ params["W_out"].T + params["b_out"]
    y_raw = np.tanh(z_out)
    g_sig = _sigmoid_np(params["gain_logit"])
    gain = 0.25 + 2.25 * g_sig
    b_tanh = np.tanh(params["bias_raw"])
    bias = 0.25 * b_tanh

    y_pre = y_raw * gain + bias
    in_bounds = ((y_pre >= -1.0) & (y_pre <= 1.0)).astype(np.float32)
    y_adj = np.clip(y_pre, -1.0, 1.0)
    y = (y_adj * active).astype(np.float32)

    if not return_cache:
        return y

    cache = {
        "s": s,
        "h_final": h,
        "active": active,
        "y_raw": y_raw,
        "g_sig": g_sig,
        "gain": gain,
        "b_tanh": b_tanh,
        "in_bounds": in_bounds,
        "layers": layer_caches,
    }
    return y, cache


def _zero_grads_np(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}


def _backward_marw_np(
    params: dict[str, np.ndarray],
    cache: dict[str, Any],
    dy: np.ndarray,
    grads: dict[str, np.ndarray],
) -> None:
    """Accumulate exact analytical parameter gradients from dy [B, L, 8]."""
    dy_adj = dy * cache["active"]
    dy_pre = dy_adj * cache["in_bounds"]

    g_sig = cache["g_sig"]
    b_tanh = cache["b_tanh"]
    grads["gain_logit"] += np.sum(dy_pre * cache["y_raw"], axis=(0, 1)) * (
        2.25 * g_sig * (1.0 - g_sig)
    )
    grads["bias_raw"] += np.sum(dy_pre, axis=(0, 1)) * (0.25 * (1.0 - b_tanh * b_tanh))

    dy_raw = dy_pre * cache["gain"]
    dz_out = dy_raw * (1.0 - cache["y_raw"] * cache["y_raw"])

    h_final = cache["h_final"]
    grads["W_out"] += dz_out.reshape(-1, OUTPUT_DIM).T @ h_final.reshape(-1, HIDDEN_DIM)
    grads["b_out"] += np.sum(dz_out, axis=(0, 1))

    dh = dz_out @ params["W_out"]
    s_flat = cache["s"].reshape(-1, STATE_DIM)
    lora_scale = LORA_ALPHA / float(LORA_RANK)

    for layer_idx in range(NUM_LAYERS - 1, -1, -1):
        lc = cache["layers"][layer_idx]
        d = lc["d"]
        sig_m = lc["sig_m"]
        mod = lc["mod"]
        d_silu = sig_m * (1.0 + mod * (1.0 - sig_m))
        dmod = dh * d_silu

        dgamma = dmod * lc["conv_out"]
        dbeta = dmod
        dconv = dmod * (1.0 + lc["gamma"])

        dfilm = np.concatenate([dgamma, dbeta], axis=-1).reshape(-1, 2 * HIDDEN_DIM)
        grads[f"W_film_{layer_idx}"] += dfilm.T @ s_flat
        grads[f"b_film_{layer_idx}"] += np.sum(dfilm, axis=0)
        grads[f"b_conv_{layer_idx}"] += np.sum(dconv, axis=(0, 1))

        dconv_flat = dconv.reshape(-1, HIDDEN_DIM)
        dw_k0 = dconv_flat.T @ lc["h_t2d"].reshape(-1, HIDDEN_DIM)
        dw_k1 = dconv_flat.T @ lc["h_td"].reshape(-1, HIDDEN_DIM)
        dw_k2 = dconv_flat.T @ lc["h_t"].reshape(-1, HIDDEN_DIM)
        dw_eff = np.stack([dw_k0, dw_k1, dw_k2], axis=1)
        d_ba = (lora_scale * dw_eff).reshape(HIDDEN_DIM, KERNEL_SIZE * HIDDEN_DIM)

        grads[f"lora_B_{layer_idx}"] += d_ba @ params[f"lora_A_{layer_idx}"].T
        grads[f"lora_A_{layer_idx}"] += params[f"lora_B_{layer_idx}"].T @ d_ba

        if layer_idx > 0:
            dh_next = dh + dconv @ lc["w_k2"]
            if dconv.shape[1] > d:
                dh_next[:, :-d, :] += dconv[:, d:, :] @ lc["w_k1"]
            if dconv.shape[1] > 2 * d:
                dh_next[:, : -2 * d, :] += dconv[:, 2 * d :, :] @ lc["w_k0"]
            dh = dh_next


def _cal_loss_and_grads_np(
    base: dict[str, np.ndarray],
    params: dict[str, np.ndarray],
    u: np.ndarray,
    y_tgt: np.ndarray,
    drop_mask: np.ndarray,
    noise_u: np.ndarray,
    delta_x: np.ndarray,
) -> tuple[float, dict[str, float], dict[str, np.ndarray]]:
    """Compute full MARW v1 calibration objective + exact analytical gradients in NumPy."""
    grads = _zero_grads_np(params)
    bsz, seq_len, _ = u.shape

    u_masked = np.concatenate([u[:, :, :16], u[:, :, 16:36] * drop_mask, u[:, :, 36:48]], axis=-1)
    y_pred, cache_masked = forward_marw_np(base, params, u_masked, return_cache=True)

    # 1. 11-lag softmin alignment
    max_lag = 20
    yp_c = y_pred[:, max_lag : seq_len - max_lag, :]
    act_c = cache_masked["active"][:, max_lag : seq_len - max_lag, :]
    w_act = (act_c > 1e-3).astype(np.float32)
    w_denom = np.maximum(np.sum(w_act, axis=(1, 2)), 1.0) * OUTPUT_DIM

    lag_dists = []
    diffs_k = []
    for k in LAG_FRAMES:
        yr_k = y_tgt[:, max_lag + k : seq_len - max_lag + k, :]
        diff_k = yp_c - yr_k
        mse_k = np.sum((diff_k * diff_k) * w_act, axis=(1, 2)) / w_denom
        lag_dists.append(mse_k)
        diffs_k.append(diff_k)

    d_mat = np.stack(lag_dists, axis=-1)  # [B, 11]
    gamma_sm = 0.02
    scaled = -d_mat / gamma_sm
    max_s = np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(scaled - max_s)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    sm_weights = exp_s / sum_exp  # [B, 11]
    lse = np.squeeze(max_s + np.log(sum_exp), axis=-1)
    loss_align = float(np.mean(-gamma_sm * (lse - math.log(len(LAG_FRAMES)))))

    dy_masked = np.zeros_like(y_pred)
    dy_center = np.zeros_like(yp_c)
    for k_idx in range(len(LAG_FRAMES)):
        w_k = sm_weights[:, k_idx, None, None] / (bsz * w_denom[:, None, None])
        dy_center += w_k * 2.0 * diffs_k[k_idx] * w_act
    dy_masked[:, max_lag : seq_len - max_lag, :] = dy_center
    _backward_marw_np(params, cache_masked, dy_masked, grads)

    # 2. Conditional InfoNCE (all-pairs X_j vs S_i within batch)
    x_human = u_masked[:, :, 0:HUMAN_DIM]
    s_state = u_masked[:, :, HUMAN_DIM:INPUT_DIM]
    x_grid = np.broadcast_to(x_human[None, :, :, :], (bsz, bsz, seq_len, HUMAN_DIM))
    s_grid = np.broadcast_to(s_state[:, None, :, :], (bsz, bsz, seq_len, STATE_DIM))
    u_pairs = np.concatenate([x_grid, s_grid], axis=-1).reshape(bsz * bsz, seq_len, INPUT_DIM)
    y_pairs_flat, cache_pairs = forward_marw_np(base, params, u_pairs, return_cache=True)
    y_pairs = y_pairs_flat.reshape(bsz, bsz, seq_len, OUTPUT_DIM)

    yp_tc = y_pairs - np.mean(y_pairs, axis=2, keepdims=True)
    yr_tc = y_tgt - np.mean(y_tgt, axis=1, keepdims=True)
    yp_f = yp_tc.reshape(bsz, bsz, -1)
    yr_f = yr_tc.reshape(bsz, 1, -1)

    dot = np.sum(yp_f * yr_f, axis=-1)
    np_sq = np.sum(yp_f * yp_f, axis=-1) + 1e-6
    nr_sq = np.sum(yr_f * yr_f, axis=-1) + 1e-6
    norm_p = np.sqrt(np_sq)
    norm_r = np.sqrt(nr_sq)
    cos_sim = dot / (norm_p * norm_r)
    logits = cos_sim / 0.15

    lmax = np.max(logits, axis=-1, keepdims=True)
    lexp = np.exp(logits - lmax)
    probs = lexp / np.sum(lexp, axis=-1, keepdims=True)
    lse_nce = np.squeeze(lmax + np.log(np.sum(lexp, axis=-1, keepdims=True)), axis=-1)
    loss_nce = float(-np.mean(np.diag(logits) - lse_nce))

    eye = np.eye(bsz, dtype=np.float32)
    pos_cos = float(np.mean(np.diag(cos_sim)))
    neg_cos = float(np.sum(cos_sim * (1.0 - eye)) / max(1, bsz * (bsz - 1)))
    nce_margin = pos_cos - neg_cos

    d_logits = (probs - eye) / float(bsz)
    d_cos = (0.08 * d_logits) / 0.15
    d_yp_f = (d_cos[:, :, None] / (norm_p * norm_r)[:, :, None]) * (
        yr_f - (dot / np_sq)[:, :, None] * yp_f
    )
    d_yp_tc = d_yp_f.reshape(bsz, bsz, seq_len, OUTPUT_DIM)
    d_y_pairs = (d_yp_tc - np.mean(d_yp_tc, axis=2, keepdims=True)).reshape(
        bsz * bsz, seq_len, OUTPUT_DIM
    )
    _backward_marw_np(params, cache_pairs, d_y_pairs, grads)

    # 3. Directional Jacobian Sensitivity Floor
    u_pert = np.concatenate([u[:, :, 0:HUMAN_DIM] + delta_x, u[:, :, HUMAN_DIM:INPUT_DIM]], axis=-1)
    y_base, cache_base = forward_marw_np(base, params, u, return_cache=True)
    y_pert, cache_pert = forward_marw_np(base, params, u_pert, return_cache=True)

    dx_norm = np.sqrt(np.sum(delta_x * delta_x, axis=-1) + 1e-8)
    dy_diff = y_pert - y_base
    dy_norm = np.sqrt(np.sum(dy_diff * dy_diff, axis=-1) + 1e-12)
    jac_ratio = dy_norm / dx_norm
    jac_win = np.mean(jac_ratio, axis=1)

    h1 = np.maximum(0.0, ALPHA_MIN_JACOBIAN - jac_ratio)
    h2 = np.maximum(0.0, (ALPHA_MIN_JACOBIAN * 1.15) - jac_win)
    y_mean_t = np.mean(y_base, axis=1, keepdims=True)
    var_t = np.var(y_base, axis=1) + 1e-8
    std_t = np.sqrt(var_t)
    mean_std = np.mean(std_t, axis=0)
    std_shortfall = np.maximum(0.0, 0.04 - mean_std)
    loss_jac = float(np.mean(h1 * h1) + 2.0 * np.mean(h2 * h2) + 0.05 * np.sum(std_shortfall))

    d_jac_ratio = (-2.0 * h1 / float(bsz * seq_len)) + (
        -4.0 * h2[:, None] / float(bsz * seq_len)
    )
    d_dy_diff = 2.5 * (d_jac_ratio / (dx_norm * dy_norm))[:, :, None] * dy_diff

    std_mask = (mean_std < 0.04).astype(np.float32)
    d_y_base_std = (
        2.5
        * (-0.05 * std_mask[None, None, :] / float(bsz * seq_len))
        * ((y_base - y_mean_t) / std_t[:, None, :])
    )

    _backward_marw_np(params, cache_pert, d_dy_diff, grads)
    _backward_marw_np(params, cache_base, -d_dy_diff + d_y_base_std, grads)

    # 4. Silence floor
    y_noise, cache_noise = forward_marw_np(base, params, noise_u, return_cache=True)
    loss_silence = float(np.mean(y_noise * y_noise))
    d_y_noise = 2.0 * (2.0 * y_noise / float(y_noise.size))
    _backward_marw_np(params, cache_noise, d_y_noise, grads)

    # 5. FiLM L2 regularization
    reg_film = 0.0
    for layer_idx in range(NUM_LAYERS):
        wf = params[f"W_film_{layer_idx}"]
        bf = params[f"b_film_{layer_idx}"]
        reg_film += float(np.mean(wf * wf) + np.mean(bf * bf))
        grads[f"W_film_{layer_idx}"] += 1e-3 * (2.0 / float(wf.size)) * wf
        grads[f"b_film_{layer_idx}"] += 1e-3 * (2.0 / float(bf.size)) * bf

    total_loss = loss_align + 0.08 * loss_nce + 2.5 * loss_jac + 2.0 * loss_silence + 1e-3 * reg_film
    aux = {
        "alignmentLoss": loss_align,
        "infonceLoss": loss_nce,
        "infoNceMargin": nce_margin,
        "jacobianMin": float(np.min(jac_win)),
        "silenceLoss": loss_silence,
    }
    return float(total_loss), aux, grads


def _dpo_loss_and_grads_np(
    base: dict[str, np.ndarray],
    params: dict[str, np.ndarray],
    u_pos: np.ndarray,
    y_pos: np.ndarray,
    m_pos: np.ndarray,
    y_ref_pos: np.ndarray,
    u_neg: np.ndarray,
    y_neg: np.ndarray,
    m_neg: np.ndarray,
    y_ref_neg: np.ndarray,
    u_rep: np.ndarray,
    y_rep: np.ndarray,
    y_ref_rep: np.ndarray,
    delta_x: np.ndarray,
) -> tuple[float, dict[str, float], dict[str, np.ndarray]]:
    """Closed-form Gaussian trajectory DPO + replay + KL anchor + Jacobian floor in NumPy."""
    grads = _zero_grads_np(params)

    yp_pos, cache_pos = forward_marw_np(base, params, u_pos, return_cache=True)
    yp_neg, cache_neg = forward_marw_np(base, params, u_neg, return_cache=True)

    denom_pos = np.maximum(np.sum(m_pos, axis=(1, 2)), 1.0) * OUTPUT_DIM
    denom_neg = np.maximum(np.sum(m_neg, axis=(1, 2)), 1.0) * OUTPUT_DIM

    diff_pos = yp_pos - y_pos
    diff_neg = yp_neg - y_neg
    err_cur_pos = np.sum((diff_pos * diff_pos) * m_pos, axis=(1, 2)) / denom_pos
    err_ref_pos = np.sum(((y_pos - y_ref_pos) ** 2) * m_pos, axis=(1, 2)) / denom_pos
    err_cur_neg = np.sum((diff_neg * diff_neg) * m_neg, axis=(1, 2)) / denom_neg
    err_ref_neg = np.sum(((y_neg - y_ref_neg) ** 2) * m_neg, axis=(1, 2)) / denom_neg

    beta_eff = 12.0
    logits = -beta_eff * ((err_cur_pos - err_ref_pos) - (err_cur_neg - err_ref_neg))
    loss_dpo = float(np.mean(np.logaddexp(0.0, -logits)))
    # d(softplus(-logits))/dlogits = -sigmoid(-logits)
    sig_neg = float(np.mean(1.0 / (1.0 + np.exp(np.clip(logits, -30.0, 30.0)))))
    d_err_pos = sig_neg * beta_eff
    d_err_neg = -sig_neg * beta_eff

    dy_pos = (d_err_pos / denom_pos[:, None, None]) * 2.0 * diff_pos * m_pos
    dy_neg = (d_err_neg / denom_neg[:, None, None]) * 2.0 * diff_neg * m_neg
    _backward_marw_np(params, cache_pos, dy_pos, grads)
    _backward_marw_np(params, cache_neg, dy_neg, grads)

    # Replay + KL anchor + Jacobian floor
    yp_rep, cache_rep = forward_marw_np(base, params, u_rep, return_cache=True)
    loss_replay = float(np.mean((yp_rep - y_rep) ** 2))
    loss_kl = float(np.mean((yp_rep - y_ref_rep) ** 2))

    u_pert = np.concatenate([u_rep[:, :, 0:HUMAN_DIM] + delta_x, u_rep[:, :, HUMAN_DIM:INPUT_DIM]], axis=-1)
    yp_pert, cache_pert = forward_marw_np(base, params, u_pert, return_cache=True)
    dx_norm = np.sqrt(np.sum(delta_x * delta_x, axis=-1) + 1e-8)
    dy_diff = yp_pert - yp_rep
    dy_norm = np.sqrt(np.sum(dy_diff * dy_diff, axis=-1) + 1e-12)
    jac_ratio = dy_norm / dx_norm
    hinge = np.maximum(0.0, ALPHA_MIN_JACOBIAN - jac_ratio)
    loss_jac = float(np.mean(hinge * hinge))

    dy_rep = (0.45 * 2.0 * (yp_rep - y_rep) + 0.8 * 2.0 * (yp_rep - y_ref_rep)) / float(yp_rep.size)
    d_dy_diff = 1.0 * (-2.0 * hinge / float(jac_ratio.size) / (dx_norm * dy_norm))[:, :, None] * dy_diff

    _backward_marw_np(params, cache_pert, d_dy_diff, grads)
    _backward_marw_np(params, cache_rep, dy_rep - d_dy_diff, grads)

    total = loss_dpo + 0.45 * loss_replay + 0.8 * loss_kl + 1.0 * loss_jac
    return (
        float(total),
        {
            "dpoLoss": loss_dpo,
            "replayLoss": loss_replay,
            "klLoss": loss_kl,
            "jacobianMin": float(np.min(jac_ratio)),
        },
        grads,
    )


def _adamw_step_np(
    params: dict[str, np.ndarray],
    m: dict[str, np.ndarray],
    v: dict[str, np.ndarray],
    step: int,
    grads: dict[str, np.ndarray],
    lr: float,
    weight_decay: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> int:
    step += 1
    bc1 = 1.0 - (beta1**step)
    bc2 = 1.0 - (beta2**step)
    for k, p_val in params.items():
        g = grads[k]
        m[k] = beta1 * m[k] + (1.0 - beta1) * g
        v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
        m_hat = m[k] / bc1
        v_hat = v[k] / bc2
        params[k] = (p_val * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)).astype(
            np.float32
        )
    return step


# ---------------------------------------------------------------------------
# 15 ms Pre-Deploy Validator & Trust-Region Pullback
# ---------------------------------------------------------------------------


def validate_candidate_np(
    base: dict[str, np.ndarray],
    cand_params: dict[str, np.ndarray],
    prev_params: dict[str, np.ndarray],
    probe_x: np.ndarray,
    enforce_trust_region: bool = False,
) -> dict[str, Any]:
    """Verify finiteness, zero-input gate (< 1e-6), Jacobian floor (>= 0.12), and DPO trust region."""
    t0 = time.perf_counter()

    for k, v in cand_params.items():
        if not np.all(np.isfinite(v)):
            return {
                "validatorPassed": False,
                "reason": f"non_finite_tensor:{k}",
                "validateMs": round((time.perf_counter() - t0) * 1000.0, 2),
                "zeroGateMaxAbs": 1.0,
                "jacobianMin": 0.0,
                "maxDeltaOutput": 0.0,
                "params": prev_params,
            }

    if len(probe_x) < CAL_BATCH:
        px = probe_x[np.arange(CAL_BATCH) % len(probe_x)].copy()
    else:
        px = probe_x[:CAL_BATCH].copy()

    if float(np.max(np.abs(px[:, :, :HUMAN_DIM]))) < 0.05:
        px[:, :, 0] = 0.5
        px[:, :, 15] = 1.0

    u_zero = np.concatenate(
        [np.zeros((CAL_BATCH, CAL_LEN, HUMAN_DIM), dtype=np.float32), px[:, :, HUMAN_DIM:]],
        axis=-1,
    )

    dx_real = np.zeros((CAL_BATCH, CAL_LEN, HUMAN_DIM), dtype=np.float32)
    dx_real[:, 4:, :] = px[:, 4:, :HUMAN_DIM] - px[:, :-4, :HUMAN_DIM]
    dx_real[:, :4, :] = px[:, 4:8, :HUMAN_DIM] - px[:, :4, :HUMAN_DIM]
    rng = np.random.default_rng(99)
    dx_canon = np.zeros((CAL_BATCH, CAL_LEN, HUMAN_DIM), dtype=np.float32)
    dx_canon[:, :, 0] = 0.18
    dx_canon[:, :, 16] = 0.12
    dx_canon[:, :, 28] = 0.12
    dx_rand = rng.normal(0.0, 0.08, size=(CAL_BATCH, CAL_LEN, HUMAN_DIM)).astype(np.float32)
    dx_np = np.where(np.linalg.norm(dx_real, axis=-1, keepdims=True) > 0.05, dx_real, dx_canon + dx_rand)
    u_pert = np.concatenate([px[:, :, :HUMAN_DIM] + dx_np, px[:, :, HUMAN_DIM:]], axis=-1)
    dx_norm = np.sqrt(np.sum(dx_np * dx_np, axis=-1) + 1e-8)

    y_prev = forward_marw_np(base, prev_params, px)

    def _probe(p_cand: dict[str, np.ndarray]) -> tuple[float, float, float]:
        y_z = forward_marw_np(base, p_cand, u_zero)
        y_a = forward_marw_np(base, p_cand, px)
        y_p = forward_marw_np(base, p_cand, u_pert)
        dy_norm = np.sqrt(np.sum((y_p - y_a) ** 2, axis=-1) + 1e-12)
        j_min = float(np.min(np.mean(dy_norm / dx_norm, axis=1)))
        z_max = float(np.max(np.abs(y_z)))
        drift = float(np.sqrt(np.mean((y_a - y_prev) ** 2)))
        return z_max, j_min, drift

    active_params = cand_params
    zmax, jmin, drift_val = _probe(active_params)

    if enforce_trust_region and drift_val > TRUST_REGION_DELTA:
        alpha = min(1.0, (TRUST_REGION_DELTA * 0.88) / (drift_val + 1e-8))
        for _ in range(10):
            blended = {
                k: ((1.0 - alpha) * prev_params[k] + alpha * cand_params[k]).astype(np.float32)
                for k in cand_params
            }
            zmax, jmin, drift_val = _probe(blended)
            active_params = blended
            if drift_val <= TRUST_REGION_DELTA:
                break
            alpha *= min(0.60, (TRUST_REGION_DELTA * 0.88) / (drift_val + 1e-8))
        if drift_val > TRUST_REGION_DELTA:
            active_params = prev_params
            zmax, jmin, drift_val = _probe(active_params)

    passed = (
        math.isfinite(zmax)
        and math.isfinite(jmin)
        and math.isfinite(drift_val)
        and zmax < 1e-6
        and jmin >= (ALPHA_MIN_JACOBIAN * 0.8)
        and (not enforce_trust_region or drift_val <= TRUST_REGION_DELTA)
    )
    return {
        "validatorPassed": bool(passed),
        "zeroGateMaxAbs": round(zmax, 8),
        "jacobianMin": round(jmin, 5),
        "maxDeltaOutput": round(drift_val, 6),
        "validateMs": round((time.perf_counter() - t0) * 1000.0, 2),
        "params": active_params,
    }


# ---------------------------------------------------------------------------
# Optional PyTorch / MLX Training Backends
# ---------------------------------------------------------------------------


def _run_torch_calibrate(
    base_np: dict[str, np.ndarray],
    init_params_np: dict[str, np.ndarray],
    xs: np.ndarray,
    ys: np.ndarray,
    steps: int,
    device_tag: str,
) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
    import torch
    import torch.nn.functional as F

    torch_dev = torch.device(
        "cuda" if device_tag == "cuda" else ("mps" if device_tag == "mps" else "cpu")
    )
    base_t = {k: torch.tensor(v, dtype=torch.float32, device=torch_dev) for k, v in base_np.items()}
    params_t = {
        k: torch.nn.Parameter(torch.tensor(v, dtype=torch.float32, device=torch_dev))
        for k, v in init_params_np.items()
    }
    opt = torch.optim.AdamW(params_t.values(), lr=4e-3, weight_decay=1e-4)

    def fwd(u_t: torch.Tensor) -> torch.Tensor:
        key_a = torch.clamp(torch.max(torch.abs(u_t[..., 0:16]), dim=-1, keepdim=True).values, 0.0, 1.0)
        voc_a = torch.clamp(torch.max(torch.abs(u_t[..., 16:28]), dim=-1, keepdim=True).values, 0.0, 1.0)
        ana_a = torch.clamp(torch.max(torch.abs(u_t[..., 28:36]), dim=-1, keepdim=True).values, 0.0, 1.0)
        active = torch.maximum(key_a, torch.maximum(voc_a, ana_a))

        s = u_t[..., HUMAN_DIM:INPUT_DIM]
        h = F.silu(F.linear(u_t, base_t["W_in"], base_t["b_in"]))
        lora_scale = LORA_ALPHA / float(LORA_RANK)

        for layer_idx, d in enumerate(DILATIONS):
            w_eff = base_t[f"W_base_{layer_idx}"] + lora_scale * (
                params_t[f"lora_B_{layer_idx}"] @ params_t[f"lora_A_{layer_idx}"]
            ).reshape(HIDDEN_DIM, KERNEL_SIZE, HIDDEN_DIM)
            # Torch conv1d expects [B, C, L] and [out_ch, in_ch, k]
            w_torch = w_eff.permute(0, 2, 1)
            h_c = h.permute(0, 2, 1)
            h_pad = F.pad(h_c, (2 * d, 0))
            conv_out = F.conv1d(h_pad, w_torch, bias=params_t[f"b_conv_{layer_idx}"], dilation=d).permute(
                0, 2, 1
            )
            film = F.linear(s, params_t[f"W_film_{layer_idx}"], params_t[f"b_film_{layer_idx}"])
            gamma = film[..., :HIDDEN_DIM]
            beta = film[..., HIDDEN_DIM:]
            h = h + F.silu((1.0 + gamma) * conv_out + beta)

        y_raw = torch.tanh(F.linear(h, params_t["W_out"], params_t["b_out"]))
        gain = 0.25 + 2.25 * torch.sigmoid(params_t["gain_logit"])
        bias = 0.25 * torch.tanh(params_t["bias_raw"])
        y_adj = torch.clamp(y_raw * gain + bias, -1.0, 1.0)
        return y_adj * active

    xs_t = torch.tensor(xs, dtype=torch.float32, device=torch_dev)
    ys_t = torch.tensor(ys, dtype=torch.float32, device=torch_dev)
    n_wins = len(xs)
    rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFFFFFF)

    last_loss = 0.0
    last_aux: dict[str, float] = {}
    for _ in range(steps):
        if n_wins >= CAL_BATCH:
            idx = torch.tensor(rng.choice(n_wins, size=CAL_BATCH, replace=False), device=torch_dev)
        else:
            idx = torch.tensor(rng.integers(0, n_wins, size=CAL_BATCH), device=torch_dev)
        bx = xs_t[idx]
        by = ys_t[idx]

        key_present = (torch.max(torch.abs(bx[:, :, 0:16]), dim=1).values.max(dim=1).values > 1e-3)[
            :, None, None
        ]
        drop_v = torch.where(
            key_present, (torch.rand((CAL_BATCH, 1, 1), device=torch_dev) >= 0.30).float(), 1.0
        )
        drop_a = torch.where(
            key_present, (torch.rand((CAL_BATCH, 1, 1), device=torch_dev) >= 0.30).float(), 1.0
        )
        drop_mask = torch.cat([drop_v.expand(-1, CAL_LEN, 12), drop_a.expand(-1, CAL_LEN, 8)], dim=-1)
        u_masked = torch.cat([bx[:, :, :16], bx[:, :, 16:36] * drop_mask, bx[:, :, 36:48]], dim=-1)

        opt.zero_grad()
        y_pred = fwd(u_masked)

        max_lag = 20
        yp_c = y_pred[:, max_lag : CAL_LEN - max_lag, :]
        act_c = torch.clamp(
            torch.max(torch.abs(u_masked[:, max_lag : CAL_LEN - max_lag, :HUMAN_DIM]), dim=-1, keepdim=True).values,
            0.0,
            1.0,
        )
        w_act = (act_c > 1e-3).float()
        w_denom = torch.maximum(w_act.sum(dim=(1, 2)), torch.tensor(1.0, device=torch_dev)) * OUTPUT_DIM
        lag_dists = [
            (((yp_c - by[:, max_lag + k : CAL_LEN - max_lag + k, :]) ** 2) * w_act).sum(dim=(1, 2))
            / w_denom
            for k in LAG_FRAMES
        ]
        d_mat = torch.stack(lag_dists, dim=-1)
        gamma_sm = 0.02
        loss_align = (-gamma_sm * (torch.logsumexp(-d_mat / gamma_sm, dim=-1) - math.log(len(LAG_FRAMES)))).mean()

        x_h = u_masked[:, :, 0:HUMAN_DIM]
        s_st = u_masked[:, :, HUMAN_DIM:INPUT_DIM]
        u_pairs = torch.cat(
            [
                x_h[None, :, :, :].expand(CAL_BATCH, CAL_BATCH, CAL_LEN, HUMAN_DIM),
                s_st[:, None, :, :].expand(CAL_BATCH, CAL_BATCH, CAL_LEN, STATE_DIM),
            ],
            dim=-1,
        ).reshape(CAL_BATCH * CAL_BATCH, CAL_LEN, INPUT_DIM)
        y_pairs = fwd(u_pairs).reshape(CAL_BATCH, CAL_BATCH, CAL_LEN, OUTPUT_DIM)
        yp_f = (y_pairs - y_pairs.mean(dim=2, keepdim=True)).reshape(CAL_BATCH, CAL_BATCH, -1)
        yr_f = (by - by.mean(dim=1, keepdim=True)).reshape(CAL_BATCH, 1, -1)
        cos_sim = (yp_f * yr_f).sum(dim=-1) / (
            torch.sqrt((yp_f**2).sum(dim=-1) + 1e-6) * torch.sqrt((yr_f**2).sum(dim=-1) + 1e-6)
        )
        logits = cos_sim / 0.15
        loss_nce = -(torch.diag(logits) - torch.logsumexp(logits, dim=-1)).mean()
        eye = torch.eye(CAL_BATCH, device=torch_dev)
        nce_margin = float((torch.diag(cos_sim).mean() - (cos_sim * (1.0 - eye)).sum() / (CAL_BATCH * (CAL_BATCH - 1))).detach())

        delta_x = torch.randn((CAL_BATCH, CAL_LEN, HUMAN_DIM), device=torch_dev) * 0.10
        u_pert = torch.cat([bx[:, :, :HUMAN_DIM] + delta_x, bx[:, :, HUMAN_DIM:]], dim=-1)
        y_base = fwd(bx)
        y_pert = fwd(u_pert)
        dx_norm = torch.sqrt((delta_x**2).sum(dim=-1) + 1e-8)
        dy_norm = torch.sqrt(((y_pert - y_base) ** 2).sum(dim=-1) + 1e-12)
        jac_ratio = dy_norm / dx_norm
        jac_win = jac_ratio.mean(dim=1)
        std_t = torch.sqrt(y_base.var(dim=1, unbiased=False) + 1e-8)
        loss_jac = (
            torch.clamp(ALPHA_MIN_JACOBIAN - jac_ratio, min=0.0).pow(2).mean()
            + 2.0 * torch.clamp(ALPHA_MIN_JACOBIAN * 1.15 - jac_win, min=0.0).pow(2).mean()
            + 0.05 * torch.clamp(0.04 - std_t.mean(dim=0), min=0.0).sum()
        )

        noise_x = torch.clamp(torch.randn((CAL_BATCH, CAL_LEN, HUMAN_DIM), device=torch_dev) * 0.0025, -0.008, 0.008)
        y_noise = fwd(torch.cat([noise_x, bx[:, :, HUMAN_DIM:]], dim=-1))
        loss_silence = (y_noise**2).mean()

        reg_film = sum(
            (params_t[f"W_film_{layer_idx}"] ** 2).mean()
            + (params_t[f"b_film_{layer_idx}"] ** 2).mean()
            for layer_idx in range(NUM_LAYERS)
        )
        total = loss_align + 0.08 * loss_nce + 2.5 * loss_jac + 2.0 * loss_silence + 1e-3 * reg_film
        total.backward()
        opt.step()

        last_loss = float(total.detach())
        last_aux = {
            "alignmentLoss": float(loss_align.detach()),
            "infonceLoss": float(loss_nce.detach()),
            "infoNceMargin": nce_margin,
            "jacobianMin": float(jac_win.min().detach()),
        }

    out_params = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in params_t.items()}
    return out_params, last_loss, last_aux


def _run_torch_dpo(
    base_np: dict[str, np.ndarray],
    prev_params_np: dict[str, np.ndarray],
    ref_base_np: dict[str, np.ndarray],
    ref_params_np: dict[str, np.ndarray],
    xp: np.ndarray,
    yp: np.ndarray,
    mp: np.ndarray,
    xr: np.ndarray,
    yr: np.ndarray,
    mr: np.ndarray,
    rep_x: np.ndarray,
    rep_y: np.ndarray,
    steps: int,
    device_tag: str,
) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
    import torch
    import torch.nn.functional as F

    torch_dev = torch.device(
        "cuda" if device_tag == "cuda" else ("mps" if device_tag == "mps" else "cpu")
    )
    base_t = {k: torch.tensor(v, dtype=torch.float32, device=torch_dev) for k, v in base_np.items()}
    params_t = {
        k: torch.nn.Parameter(torch.tensor(v, dtype=torch.float32, device=torch_dev))
        for k, v in prev_params_np.items()
    }
    ref_base_t = {
        k: torch.tensor(v, dtype=torch.float32, device=torch_dev) for k, v in ref_base_np.items()
    }
    ref_t = {k: torch.tensor(v, dtype=torch.float32, device=torch_dev) for k, v in ref_params_np.items()}
    opt = torch.optim.AdamW(params_t.values(), lr=1.5e-3, weight_decay=1e-4)

    def fwd_with(b_dict: dict[str, Any], p_dict: dict[str, Any], u_t: torch.Tensor) -> torch.Tensor:
        key_a = torch.clamp(torch.max(torch.abs(u_t[..., 0:16]), dim=-1, keepdim=True).values, 0.0, 1.0)
        voc_a = torch.clamp(torch.max(torch.abs(u_t[..., 16:28]), dim=-1, keepdim=True).values, 0.0, 1.0)
        ana_a = torch.clamp(torch.max(torch.abs(u_t[..., 28:36]), dim=-1, keepdim=True).values, 0.0, 1.0)
        active = torch.maximum(key_a, torch.maximum(voc_a, ana_a))
        s = u_t[..., HUMAN_DIM:INPUT_DIM]
        h = F.silu(F.linear(u_t, b_dict["W_in"], b_dict["b_in"]))
        lora_scale = LORA_ALPHA / float(LORA_RANK)
        for layer_idx, d in enumerate(DILATIONS):
            w_eff = b_dict[f"W_base_{layer_idx}"] + lora_scale * (
                p_dict[f"lora_B_{layer_idx}"] @ p_dict[f"lora_A_{layer_idx}"]
            ).reshape(HIDDEN_DIM, KERNEL_SIZE, HIDDEN_DIM)
            h_pad = F.pad(h.permute(0, 2, 1), (2 * d, 0))
            conv_out = F.conv1d(
                h_pad, w_eff.permute(0, 2, 1), bias=p_dict[f"b_conv_{layer_idx}"], dilation=d
            ).permute(0, 2, 1)
            film = F.linear(s, p_dict[f"W_film_{layer_idx}"], p_dict[f"b_film_{layer_idx}"])
            h = h + F.silu((1.0 + film[..., :HIDDEN_DIM]) * conv_out + film[..., HIDDEN_DIM:])
        y_raw = torch.tanh(F.linear(h, p_dict["W_out"], p_dict["b_out"]))
        gain = 0.25 + 2.25 * torch.sigmoid(p_dict["gain_logit"])
        bias = 0.25 * torch.tanh(p_dict["bias_raw"])
        return torch.clamp(y_raw * gain + bias, -1.0, 1.0) * active

    u_pos = torch.tensor(xp[None, :, :], dtype=torch.float32, device=torch_dev)
    y_pos = torch.tensor(yp[None, :, :], dtype=torch.float32, device=torch_dev)
    m_pos = torch.tensor(mp[None, :, :], dtype=torch.float32, device=torch_dev)
    u_neg = torch.tensor(xr[None, :, :], dtype=torch.float32, device=torch_dev)
    y_neg = torch.tensor(yr[None, :, :], dtype=torch.float32, device=torch_dev)
    m_neg = torch.tensor(mr[None, :, :], dtype=torch.float32, device=torch_dev)
    u_rep = torch.tensor(rep_x, dtype=torch.float32, device=torch_dev)
    y_rep = torch.tensor(rep_y, dtype=torch.float32, device=torch_dev)

    with torch.no_grad():
        y_ref_pos = fwd_with(ref_base_t, ref_t, u_pos)
        y_ref_neg = fwd_with(ref_base_t, ref_t, u_neg)
        y_ref_rep = fwd_with(ref_base_t, ref_t, u_rep)

    denom_pos = torch.maximum(m_pos.sum(dim=(1, 2)), torch.tensor(1.0, device=torch_dev)) * OUTPUT_DIM
    denom_neg = torch.maximum(m_neg.sum(dim=(1, 2)), torch.tensor(1.0, device=torch_dev)) * OUTPUT_DIM

    last_loss = 0.0
    last_aux: dict[str, float] = {}
    for _ in range(steps):
        opt.zero_grad()
        yp_pos = fwd_with(base_t, params_t, u_pos)
        yp_neg = fwd_with(base_t, params_t, u_neg)
        err_cp = (((y_pos - yp_pos) ** 2) * m_pos).sum(dim=(1, 2)) / denom_pos
        err_rp = (((y_pos - y_ref_pos) ** 2) * m_pos).sum(dim=(1, 2)) / denom_pos
        err_cn = (((y_neg - yp_neg) ** 2) * m_neg).sum(dim=(1, 2)) / denom_neg
        err_rn = (((y_neg - y_ref_neg) ** 2) * m_neg).sum(dim=(1, 2)) / denom_neg
        logits = -12.0 * ((err_cp - err_rp) - (err_cn - err_rn))
        loss_dpo = F.softplus(-logits).mean()

        yp_rep = fwd_with(base_t, params_t, u_rep)
        loss_replay = ((yp_rep - y_rep) ** 2).mean()
        loss_kl = ((yp_rep - y_ref_rep) ** 2).mean()

        dx = torch.randn((u_rep.shape[0], DPO_LEN, HUMAN_DIM), device=torch_dev) * 0.12
        yp_pert = fwd_with(
            base_t, params_t, torch.cat([u_rep[:, :, :HUMAN_DIM] + dx, u_rep[:, :, HUMAN_DIM:]], dim=-1)
        )
        jac_ratio = torch.sqrt(((yp_pert - yp_rep) ** 2).sum(dim=-1) + 1e-12) / torch.sqrt(
            (dx**2).sum(dim=-1) + 1e-8
        )
        loss_jac = torch.clamp(ALPHA_MIN_JACOBIAN - jac_ratio, min=0.0).pow(2).mean()

        total = loss_dpo + 0.45 * loss_replay + 0.8 * loss_kl + 1.0 * loss_jac
        total.backward()
        opt.step()

        last_loss = float(total.detach())
        last_aux = {
            "dpoLoss": float(loss_dpo.detach()),
            "replayLoss": float(loss_replay.detach()),
            "klLoss": float(loss_kl.detach()),
            "jacobianMin": float(jac_ratio.min().detach()),
        }

    out_params = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in params_t.items()}
    return out_params, last_loss, last_aux


def _run_mlx_calibrate(
    base_np: dict[str, np.ndarray],
    init_params_np: dict[str, np.ndarray],
    xs: np.ndarray,
    ys: np.ndarray,
    steps: int,
) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
    import mlx.core as mx
    from mlx import nn

    base = {k: mx.array(v) for k, v in base_np.items()}
    params = {k: mx.array(v) for k, v in init_params_np.items()}

    def active_gate(u: mx.array) -> mx.array:
        k_a = mx.clip(mx.max(mx.abs(u[:, :, 0:16]), axis=-1, keepdims=True), 0.0, 1.0)
        v_a = mx.clip(mx.max(mx.abs(u[:, :, 16:28]), axis=-1, keepdims=True), 0.0, 1.0)
        a_a = mx.clip(mx.max(mx.abs(u[:, :, 28:36]), axis=-1, keepdims=True), 0.0, 1.0)
        return mx.maximum(k_a, mx.maximum(v_a, a_a))

    def fwd(p: dict[str, mx.array], u: mx.array) -> mx.array:
        act = active_gate(u)
        s = u[:, :, HUMAN_DIM:INPUT_DIM]
        h = nn.silu(u @ base["W_in"].T + base["b_in"])
        lora_scale = LORA_ALPHA / float(LORA_RANK)
        for layer_idx, d in enumerate(DILATIONS):
            w_eff = base[f"W_base_{layer_idx}"] + (
                p[f"lora_B_{layer_idx}"] @ p[f"lora_A_{layer_idx}"]
            ).reshape((HIDDEN_DIM, KERNEL_SIZE, HIDDEN_DIM)) * lora_scale
            h_pad = mx.pad(h, [(0, 0), (2 * d, 0), (0, 0)])
            conv_out = mx.conv1d(h_pad, w_eff, dilation=d) + p[f"b_conv_{layer_idx}"]
            film = s @ p[f"W_film_{layer_idx}"].T + p[f"b_film_{layer_idx}"]
            h = h + nn.silu((1.0 + film[:, :, :HIDDEN_DIM]) * conv_out + film[:, :, HIDDEN_DIM:])
        y_raw = mx.tanh(h @ p["W_out"].T + p["b_out"])
        gain = 0.25 + 2.25 * mx.sigmoid(p["gain_logit"])
        bias = 0.25 * mx.tanh(p["bias_raw"])
        return mx.clip(y_raw * gain + bias, -1.0, 1.0) * act

    def loss_fn(
        p: dict[str, mx.array],
        u: mx.array,
        y_tgt: mx.array,
        drop_mask: mx.array,
        noise_u: mx.array,
        delta_x: mx.array,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        u_masked = mx.concatenate([u[:, :, :16], u[:, :, 16:36] * drop_mask, u[:, :, 36:48]], axis=-1)
        y_pred = fwd(p, u_masked)
        max_lag = 20
        yp_c = y_pred[:, max_lag : CAL_LEN - max_lag, :]
        act_c = active_gate(u_masked)[:, max_lag : CAL_LEN - max_lag, :]
        w_act = (act_c > 1e-3).astype(mx.float32)
        w_denom = mx.maximum(mx.sum(w_act, axis=(1, 2)), 1.0) * OUTPUT_DIM
        d_mat = mx.stack(
            [
                mx.sum(((yp_c - y_tgt[:, max_lag + k : CAL_LEN - max_lag + k, :]) ** 2) * w_act, axis=(1, 2))
                / w_denom
                for k in LAG_FRAMES
            ],
            axis=-1,
        )
        loss_align = mx.mean(-0.02 * (mx.logsumexp(-d_mat / 0.02, axis=-1) - math.log(len(LAG_FRAMES))))

        x_h = u_masked[:, :, 0:HUMAN_DIM]
        s_st = u_masked[:, :, HUMAN_DIM:INPUT_DIM]
        u_pairs = mx.concatenate(
            [
                mx.broadcast_to(x_h[None, :, :, :], (CAL_BATCH, CAL_BATCH, CAL_LEN, HUMAN_DIM)),
                mx.broadcast_to(s_st[:, None, :, :], (CAL_BATCH, CAL_BATCH, CAL_LEN, STATE_DIM)),
            ],
            axis=-1,
        ).reshape((CAL_BATCH * CAL_BATCH, CAL_LEN, INPUT_DIM))
        y_pairs = fwd(p, u_pairs).reshape((CAL_BATCH, CAL_BATCH, CAL_LEN, OUTPUT_DIM))
        yp_f = (y_pairs - mx.mean(y_pairs, axis=2, keepdims=True)).reshape((CAL_BATCH, CAL_BATCH, -1))
        yr_f = (y_tgt - mx.mean(y_tgt, axis=1, keepdims=True)).reshape((CAL_BATCH, 1, -1))
        cos_sim = mx.sum(yp_f * yr_f, axis=-1) / (
            mx.sqrt(mx.sum(yp_f**2, axis=-1) + 1e-6) * mx.sqrt(mx.sum(yr_f**2, axis=-1) + 1e-6)
        )
        logits = cos_sim / 0.15
        loss_nce = -mx.mean(mx.diag(logits) - mx.logsumexp(logits, axis=-1))
        eye = mx.eye(CAL_BATCH)
        nce_margin = mx.mean(mx.diag(cos_sim)) - mx.sum(cos_sim * (1.0 - eye)) / float(
            CAL_BATCH * (CAL_BATCH - 1)
        )

        u_pert = mx.concatenate([u[:, :, 0:HUMAN_DIM] + delta_x, s_st], axis=-1)
        y_base = fwd(p, u)
        y_pert = fwd(p, u_pert)
        jac_ratio = mx.sqrt(mx.sum((y_pert - y_base) ** 2, axis=-1) + 1e-12) / mx.sqrt(
            mx.sum(delta_x**2, axis=-1) + 1e-8
        )
        jac_win = mx.mean(jac_ratio, axis=1)
        std_t = mx.sqrt(mx.var(y_base, axis=1) + 1e-8)
        loss_jac = (
            mx.mean(mx.maximum(0.0, ALPHA_MIN_JACOBIAN - jac_ratio) ** 2)
            + 2.0 * mx.mean(mx.maximum(0.0, (ALPHA_MIN_JACOBIAN * 1.15) - jac_win) ** 2)
            + 0.05 * mx.sum(mx.maximum(0.0, 0.04 - mx.mean(std_t, axis=0)))
        )

        loss_silence = mx.mean(fwd(p, noise_u) ** 2)
        reg_film = sum(
            mx.mean(p[f"W_film_{layer_idx}"] ** 2) + mx.mean(p[f"b_film_{layer_idx}"] ** 2)
            for layer_idx in range(NUM_LAYERS)
        )
        total = loss_align + 0.08 * loss_nce + 2.5 * loss_jac + 2.0 * loss_silence + 1e-3 * reg_film
        return total, {
            "alignmentLoss": loss_align,
            "infonceLoss": loss_nce,
            "infoNceMargin": nce_margin,
            "jacobianMin": mx.min(jac_win),
        }

    val_grad = mx.value_and_grad(loss_fn, argnums=0)
    m = {k: mx.zeros_like(v) for k, v in params.items()}
    v_opt = {k: mx.zeros_like(v) for k, v in params.items()}
    xs_mx = mx.array(xs)
    ys_mx = mx.array(ys)
    n_wins = len(xs)
    rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFFFFFF)

    loss_val = mx.array(0.0)
    aux: dict[str, mx.array] = {}
    for step_idx in range(1, steps + 1):
        b_idx = (
            mx.array(rng.choice(n_wins, size=CAL_BATCH, replace=False))
            if n_wins >= CAL_BATCH
            else mx.array(rng.integers(0, n_wins, size=CAL_BATCH))
        )
        bx = xs_mx[b_idx]
        by = ys_mx[b_idx]
        key_present = (mx.max(mx.abs(bx[:, :, 0:16]), axis=(1, 2)) > 1e-3)[:, None, None]
        drop_v = mx.where(key_present, (mx.random.uniform(shape=(CAL_BATCH, 1, 1)) >= 0.30).astype(mx.float32), 1.0)
        drop_a = mx.where(key_present, (mx.random.uniform(shape=(CAL_BATCH, 1, 1)) >= 0.30).astype(mx.float32), 1.0)
        drop_mask = mx.concatenate(
            [mx.broadcast_to(drop_v, (CAL_BATCH, CAL_LEN, 12)), mx.broadcast_to(drop_a, (CAL_BATCH, CAL_LEN, 8))],
            axis=-1,
        )
        noise_u = mx.concatenate(
            [mx.clip(mx.random.normal((CAL_BATCH, CAL_LEN, HUMAN_DIM)) * 0.0025, -0.008, 0.008), bx[:, :, HUMAN_DIM:]],
            axis=-1,
        )
        delta_x = mx.random.normal((CAL_BATCH, CAL_LEN, HUMAN_DIM)) * 0.10
        (loss_val, aux), grads = val_grad(params, bx, by, drop_mask, noise_u, delta_x)
        bc1 = 1.0 - (0.9**step_idx)
        bc2 = 1.0 - (0.999**step_idx)
        for k, p_val in params.items():
            g = grads[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v_opt[k] = 0.999 * v_opt[k] + 0.001 * (g * g)
            params[k] = p_val * (1.0 - 4e-3 * 1e-4) - 4e-3 * (m[k] / bc1) / (mx.sqrt(v_opt[k] / bc2) + 1e-8)
        if step_idx % 25 == 0 or step_idx == steps:
            mx.eval(loss_val, aux, params, m, v_opt)

    return (
        {k: np.asarray(val, dtype=np.float32) for k, val in params.items()},
        float(loss_val),
        {k: float(val) for k, val in aux.items()},
    )


def _run_mlx_dpo(
    base_np: dict[str, np.ndarray],
    prev_params_np: dict[str, np.ndarray],
    ref_base_np: dict[str, np.ndarray],
    ref_params_np: dict[str, np.ndarray],
    xp: np.ndarray,
    yp: np.ndarray,
    mp: np.ndarray,
    xr: np.ndarray,
    yr: np.ndarray,
    mr: np.ndarray,
    rep_x: np.ndarray,
    rep_y: np.ndarray,
    steps: int,
) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
    import mlx.core as mx
    from mlx import nn

    base = {k: mx.array(v) for k, v in base_np.items()}
    params = {k: mx.array(v) for k, v in prev_params_np.items()}
    ref_base = {k: mx.array(v) for k, v in ref_base_np.items()}
    ref = {k: mx.array(v) for k, v in ref_params_np.items()}

    def fwd(b: dict[str, mx.array], p: dict[str, mx.array], u: mx.array) -> mx.array:
        k_a = mx.clip(mx.max(mx.abs(u[:, :, 0:16]), axis=-1, keepdims=True), 0.0, 1.0)
        v_a = mx.clip(mx.max(mx.abs(u[:, :, 16:28]), axis=-1, keepdims=True), 0.0, 1.0)
        a_a = mx.clip(mx.max(mx.abs(u[:, :, 28:36]), axis=-1, keepdims=True), 0.0, 1.0)
        act = mx.maximum(k_a, mx.maximum(v_a, a_a))
        s = u[:, :, HUMAN_DIM:INPUT_DIM]
        h = nn.silu(u @ b["W_in"].T + b["b_in"])
        lora_scale = LORA_ALPHA / float(LORA_RANK)
        for layer_idx, d in enumerate(DILATIONS):
            w_eff = b[f"W_base_{layer_idx}"] + (
                p[f"lora_B_{layer_idx}"] @ p[f"lora_A_{layer_idx}"]
            ).reshape((HIDDEN_DIM, KERNEL_SIZE, HIDDEN_DIM)) * lora_scale
            h_pad = mx.pad(h, [(0, 0), (2 * d, 0), (0, 0)])
            conv_out = mx.conv1d(h_pad, w_eff, dilation=d) + p[f"b_conv_{layer_idx}"]
            film = s @ p[f"W_film_{layer_idx}"].T + p[f"b_film_{layer_idx}"]
            h = h + nn.silu((1.0 + film[:, :, :HIDDEN_DIM]) * conv_out + film[:, :, HIDDEN_DIM:])
        y_raw = mx.tanh(h @ p["W_out"].T + p["b_out"])
        return mx.clip(y_raw * (0.25 + 2.25 * mx.sigmoid(p["gain_logit"])) + 0.25 * mx.tanh(p["bias_raw"]), -1.0, 1.0) * act

    u_pos = mx.array(xp[None, :, :])
    y_pos = mx.array(yp[None, :, :])
    m_pos = mx.array(mp[None, :, :])
    u_neg = mx.array(xr[None, :, :])
    y_neg = mx.array(yr[None, :, :])
    m_neg = mx.array(mr[None, :, :])
    u_rep = mx.array(rep_x)
    y_rep = mx.array(rep_y)
    y_ref_pos = fwd(ref_base, ref, u_pos)
    y_ref_neg = fwd(ref_base, ref, u_neg)
    y_ref_rep = fwd(ref_base, ref, u_rep)
    mx.eval(y_ref_pos, y_ref_neg, y_ref_rep)

    def dpo_loss_fn(p: dict[str, mx.array], dx: mx.array) -> tuple[mx.array, dict[str, mx.array]]:
        yp_pos = fwd(base, p, u_pos)
        yp_neg = fwd(base, p, u_neg)
        d_pos = mx.maximum(mx.sum(m_pos, axis=(1, 2)), 1.0) * OUTPUT_DIM
        d_neg = mx.maximum(mx.sum(m_neg, axis=(1, 2)), 1.0) * OUTPUT_DIM
        err_cp = mx.sum(((y_pos - yp_pos) ** 2) * m_pos, axis=(1, 2)) / d_pos
        err_rp = mx.sum(((y_pos - y_ref_pos) ** 2) * m_pos, axis=(1, 2)) / d_pos
        err_cn = mx.sum(((y_neg - yp_neg) ** 2) * m_neg, axis=(1, 2)) / d_neg
        err_rn = mx.sum(((y_neg - y_ref_neg) ** 2) * m_neg, axis=(1, 2)) / d_neg
        logits = -12.0 * ((err_cp - err_rp) - (err_cn - err_rn))
        loss_dpo = mx.mean(nn.softplus(-logits))

        yp_rep = fwd(base, p, u_rep)
        loss_replay = mx.mean((yp_rep - y_rep) ** 2)
        loss_kl = mx.mean((yp_rep - y_ref_rep) ** 2)
        yp_pert = fwd(
            base, p, mx.concatenate([u_rep[:, :, :HUMAN_DIM] + dx, u_rep[:, :, HUMAN_DIM:]], axis=-1)
        )
        jac_ratio = mx.sqrt(mx.sum((yp_pert - yp_rep) ** 2, axis=-1) + 1e-12) / mx.sqrt(
            mx.sum(dx**2, axis=-1) + 1e-8
        )
        loss_jac = mx.mean(mx.maximum(0.0, ALPHA_MIN_JACOBIAN - jac_ratio) ** 2)
        total = loss_dpo + 0.45 * loss_replay + 0.8 * loss_kl + 1.0 * loss_jac
        return total, {
            "dpoLoss": loss_dpo,
            "replayLoss": loss_replay,
            "klLoss": loss_kl,
            "jacobianMin": mx.min(jac_ratio),
        }

    val_grad = mx.value_and_grad(dpo_loss_fn, argnums=0)
    m = {k: mx.zeros_like(v) for k, v in params.items()}
    v_opt = {k: mx.zeros_like(v) for k, v in params.items()}
    rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFFFFFF)
    loss_val = mx.array(0.0)
    aux: dict[str, mx.array] = {}
    for step_idx in range(1, steps + 1):
        dx = mx.array(rng.normal(0.0, 0.12, size=(rep_x.shape[0], DPO_LEN, HUMAN_DIM)).astype(np.float32))
        (loss_val, aux), grads = val_grad(params, dx)
        bc1 = 1.0 - (0.9**step_idx)
        bc2 = 1.0 - (0.999**step_idx)
        for k, p_val in params.items():
            g = grads[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v_opt[k] = 0.999 * v_opt[k] + 0.001 * (g * g)
            params[k] = p_val * (1.0 - 1.5e-3 * 1e-4) - 1.5e-3 * (m[k] / bc1) / (mx.sqrt(v_opt[k] / bc2) + 1e-8)
        if step_idx == steps:
            mx.eval(loss_val, aux, params)

    return (
        {k: np.asarray(val, dtype=np.float32) for k, val in params.items()},
        float(loss_val),
        {k: float(val) for k, val in aux.items()},
    )


# ---------------------------------------------------------------------------
# Public Portable MarwTrainer Service
# ---------------------------------------------------------------------------


class MarwTrainer:
    """Thread-safe MARW v1 personal residual trainer managing profiles, replay buffer & validation."""

    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self.backend_name = detect_marw_backend_name(config.device)
        self.device_tag, _ = resolve_device(config.device)

    def _profile_dir(self, profile_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (profile_id or "default"))
        p = self.config.profiles_path / safe
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _load_index(self, profile_id: str) -> dict[str, Any]:
        idx_path = self._profile_dir(profile_id) / "profile_index.json"
        if idx_path.is_file():
            try:
                return json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to read profile index '%s': %s", idx_path, exc)
        return {"profileId": profile_id, "nextVersion": 1, "activeSnapshot": 0, "anchorSnapshot": 0}

    def _save_index(self, profile_id: str, idx: dict[str, Any]) -> None:
        idx_path = self._profile_dir(profile_id) / "profile_index.json"
        tmp = idx_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(idx, indent=2), encoding="utf-8")
        os.replace(tmp, idx_path)

    def _update_replay_buffer(
        self, profile_id: str, xs: np.ndarray, ys: np.ndarray, is_anchor: bool
    ) -> None:
        rpath = self._profile_dir(profile_id) / "replay_buffer.npz"
        anchor_x = np.empty((0, CAL_LEN, INPUT_DIM), dtype=np.float32)
        anchor_y = np.empty((0, CAL_LEN, OUTPUT_DIM), dtype=np.float32)
        hist_x = np.empty((0, CAL_LEN, INPUT_DIM), dtype=np.float32)
        hist_y = np.empty((0, CAL_LEN, OUTPUT_DIM), dtype=np.float32)

        if rpath.is_file():
            try:
                with np.load(rpath) as data:
                    anchor_x = np.asarray(data["anchor_x"], dtype=np.float32)
                    anchor_y = np.asarray(data["anchor_y"], dtype=np.float32)
                    hist_x = np.asarray(data["hist_x"], dtype=np.float32)
                    hist_y = np.asarray(data["hist_y"], dtype=np.float32)
            except Exception as exc:
                logger.warning("Failed to load replay buffer '%s': %s", rpath, exc)

        per_win = CAL_LEN * (INPUT_DIM + OUTPUT_DIM) * 4
        half_cap = max(8, ((MAX_REPLAY_BYTES // per_win) - 8) // 2)
        if is_anchor:
            anchor_x = np.concatenate([anchor_x, xs], axis=0) if len(anchor_x) else xs
            anchor_y = np.concatenate([anchor_y, ys], axis=0) if len(anchor_y) else ys
            if len(anchor_x) > half_cap:
                pick = np.linspace(0, len(anchor_x) - 1, half_cap, dtype=np.int64)
                anchor_x, anchor_y = anchor_x[pick], anchor_y[pick]
        else:
            hist_x = np.concatenate([hist_x, xs], axis=0) if len(hist_x) else xs
            hist_y = np.concatenate([hist_y, ys], axis=0) if len(hist_y) else ys
            if len(hist_x) > half_cap:
                tension = np.mean(hist_x[:, :, 40], axis=1)
                density = np.mean(hist_x[:, :, 39], axis=1)
                strata = np.lexsort((density, tension))
                pick = strata[np.linspace(0, len(strata) - 1, half_cap, dtype=np.int64)]
                hist_x, hist_y = hist_x[pick], hist_y[pick]

        tmp = rpath.with_suffix(".tmp.npz")
        with tmp.open("wb") as fh:
            np.savez(fh, anchor_x=anchor_x, anchor_y=anchor_y, hist_x=hist_x, hist_y=hist_y)
        os.replace(tmp, rpath)

    def _sample_replay_batch(
        self,
        profile_id: str,
        batch_size: int,
        rng: np.random.Generator,
        fallback_x: np.ndarray,
        fallback_y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rpath = self._profile_dir(profile_id) / "replay_buffer.npz"
        if not rpath.is_file():
            idx = rng.integers(0, len(fallback_x), size=batch_size)
            return fallback_x[idx], fallback_y[idx]
        with np.load(rpath) as data:
            ax, ay, hx, hy = data["anchor_x"], data["anchor_y"], data["hist_x"], data["hist_y"]
        n_a = batch_size // 2 if len(ax) and len(hx) else (batch_size if len(ax) else 0)
        n_h = batch_size - n_a if len(hx) else 0
        px, py = [], []
        if n_a > 0 and len(ax):
            ia = rng.integers(0, len(ax), size=n_a)
            px.append(ax[ia])
            py.append(ay[ia])
        if n_h > 0 and len(hx):
            ih = rng.integers(0, len(hx), size=n_h)
            px.append(hx[ih])
            py.append(hy[ih])
        if not px:
            idx = rng.integers(0, len(fallback_x), size=batch_size)
            return fallback_x[idx], fallback_y[idx]
        bx = np.concatenate(px, axis=0)
        by = np.concatenate(py, axis=0)
        if len(bx) < batch_size:
            ex = rng.integers(0, len(fallback_x), size=batch_size - len(bx))
            bx = np.concatenate([bx, fallback_x[ex]], axis=0)
            by = np.concatenate([by, fallback_y[ex]], axis=0)
        return bx.astype(np.float32), by.astype(np.float32)

    def _save_local_marw(
        self, profile_id: str, blob: bytes, snap_ver: int, is_anchor: bool
    ) -> None:
        pdir = self._profile_dir(profile_id)
        (pdir / f"weights_v{snap_ver:03d}.marw").write_bytes(blob)
        (pdir / "weights_merged.marw").write_bytes(blob)
        idx = self._load_index(profile_id)
        idx["nextVersion"] = max(int(idx.get("nextVersion", 1)), snap_ver + 1)
        idx["activeSnapshot"] = snap_ver
        if is_anchor or int(idx.get("anchorSnapshot", 0)) == 0:
            idx["anchorSnapshot"] = snap_ver
        self._save_index(profile_id, idx)

    def _load_local_marw(self, profile_id: str, version: int | None = None) -> tuple[int, bytes] | None:
        pdir = self._profile_dir(profile_id)
        idx = self._load_index(profile_id)
        ver = version if version is not None else int(idx.get("activeSnapshot", 0))
        if ver > 0:
            vpath = pdir / f"weights_v{ver:03d}.marw"
            if vpath.is_file():
                return ver, vpath.read_bytes()
        merged = pdir / "weights_merged.marw"
        if merged.is_file():
            raw = merged.read_bytes()
            h_ver, _ = unpack_marw_bytes(raw)
            return h_ver, raw
        return None

    def _run_numpy_calibrate(
        self,
        base_np: dict[str, np.ndarray],
        init_params: dict[str, np.ndarray],
        xs: np.ndarray,
        ys: np.ndarray,
        steps: int,
    ) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
        params = {k: v.copy() for k, v in init_params.items()}
        m = _zero_grads_np(params)
        v_opt = _zero_grads_np(params)
        opt_step = 0
        rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFFFFFF)
        n_wins = len(xs)

        last_loss = 0.0
        last_aux: dict[str, float] = {}
        for _ in range(steps):
            if n_wins >= CAL_BATCH:
                idx = rng.choice(n_wins, size=CAL_BATCH, replace=False)
            else:
                idx = rng.integers(0, n_wins, size=CAL_BATCH)
            bx = xs[idx]
            by = ys[idx]

            key_present = (np.max(np.abs(bx[:, :, 0:16]), axis=(1, 2)) > 1e-3)[:, None, None]
            drop_v = np.where(key_present, (rng.random((CAL_BATCH, 1, 1)) >= 0.30).astype(np.float32), 1.0)
            drop_a = np.where(key_present, (rng.random((CAL_BATCH, 1, 1)) >= 0.30).astype(np.float32), 1.0)
            drop_mask = np.concatenate(
                [np.broadcast_to(drop_v, (CAL_BATCH, CAL_LEN, 12)), np.broadcast_to(drop_a, (CAL_BATCH, CAL_LEN, 8))],
                axis=-1,
            )
            noise_x = np.clip(rng.normal(0.0, 0.0025, size=(CAL_BATCH, CAL_LEN, HUMAN_DIM)), -0.008, 0.008).astype(
                np.float32
            )
            noise_u = np.concatenate([noise_x, bx[:, :, HUMAN_DIM:]], axis=-1)
            delta_x = rng.normal(0.0, 0.10, size=(CAL_BATCH, CAL_LEN, HUMAN_DIM)).astype(np.float32)

            loss_val, aux, grads = _cal_loss_and_grads_np(
                base_np, params, bx, by, drop_mask, noise_u, delta_x
            )
            opt_step = _adamw_step_np(params, m, v_opt, opt_step, grads, lr=4e-3)
            last_loss = loss_val
            last_aux = aux

        return params, last_loss, last_aux

    def _run_numpy_dpo(
        self,
        base_np: dict[str, np.ndarray],
        prev_params: dict[str, np.ndarray],
        ref_base_np: dict[str, np.ndarray],
        ref_params: dict[str, np.ndarray],
        xp: np.ndarray,
        yp: np.ndarray,
        mp: np.ndarray,
        xr: np.ndarray,
        yr: np.ndarray,
        mr: np.ndarray,
        rep_x: np.ndarray,
        rep_y: np.ndarray,
        steps: int,
    ) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
        params = {k: v.copy() for k, v in prev_params.items()}
        m = _zero_grads_np(params)
        v_opt = _zero_grads_np(params)
        opt_step = 0
        rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFFFFFF)

        u_pos = xp[None, :, :]
        y_pos = yp[None, :, :]
        m_pos = mp[None, :, :]
        u_neg = xr[None, :, :]
        y_neg = yr[None, :, :]
        m_neg = mr[None, :, :]
        y_ref_pos = forward_marw_np(ref_base_np, ref_params, u_pos)
        y_ref_neg = forward_marw_np(ref_base_np, ref_params, u_neg)
        y_ref_rep = forward_marw_np(ref_base_np, ref_params, rep_x)

        last_loss = 0.0
        last_aux: dict[str, float] = {}
        for _ in range(steps):
            dx = rng.normal(0.0, 0.12, size=(rep_x.shape[0], DPO_LEN, HUMAN_DIM)).astype(np.float32)
            loss_val, aux, grads = _dpo_loss_and_grads_np(
                base_np,
                params,
                u_pos,
                y_pos,
                m_pos,
                y_ref_pos,
                u_neg,
                y_neg,
                m_neg,
                y_ref_neg,
                rep_x,
                rep_y,
                y_ref_rep,
                dx,
            )
            opt_step = _adamw_step_np(params, m, v_opt, opt_step, grads, lr=1.5e-3)
            last_loss = loss_val
            last_aux = aux
        return params, last_loss, last_aux

    def calibrate(
        self,
        *,
        profile_id: str,
        frames: Any,
        ref_residual: Any,
        song_states: Any | None = None,
        steps: int = 150,
        base_marw_base64: str | None = None,
    ) -> dict[str, Any]:
        """Run MARW v1 personal calibration, pass 15ms validator, and export exact 182,912-byte MARW."""
        with self._lock:
            steps = max(1, min(600, int(steps)))
            x_arr = _prepare_frames_array(frames, song_states=song_states)
            y_arr = np.asarray(ref_residual, dtype=np.float32)
            xs, ys = _prepare_window_dataset(x_arr, y_arr, CAL_LEN)
            self._update_replay_buffer(profile_id, xs, ys, is_anchor=True)

            if base_marw_base64:
                blob = base64.b64decode(base_marw_base64)
                prev_ver, base_np, prev_params = base_and_params_from_marw_bytes(blob)
            else:
                local = self._load_local_marw(profile_id)
                if local is not None:
                    prev_ver, blob = local
                    _, base_np, prev_params = base_and_params_from_marw_bytes(blob)
                else:
                    prev_ver = 0
                    base_np = create_frozen_base_np()
                    prev_params = create_initial_trainable_np()

            next_ver = prev_ver + 1
            t0 = time.perf_counter()

            if self.backend_name == "mlx" and _has_module("mlx.core"):
                cand_params, final_loss, aux = _run_mlx_calibrate(
                    base_np, prev_params, xs, ys, steps
                )
            elif self.backend_name.startswith("torch_") and _has_module("torch"):
                torch_dev = self.backend_name.split("_", 1)[1]
                cand_params, final_loss, aux = _run_torch_calibrate(
                    base_np, prev_params, xs, ys, steps, torch_dev
                )
            else:
                cand_params, final_loss, aux = self._run_numpy_calibrate(
                    base_np, prev_params, xs, ys, steps
                )

            train_sec = round(time.perf_counter() - t0, 4)
            val = validate_candidate_np(
                base_np, cand_params, prev_params, xs, enforce_trust_region=False
            )
            if not val["validatorPassed"]:
                raise WorkerError(
                    422,
                    "MARW_VALIDATOR_FAILED",
                    "Trained MARW candidate failed pre-deploy safety gates.",
                    detail=str({k: v for k, v in val.items() if k != "params"}),
                )

            merged = merge_params_np(base_np, val["params"])
            marw_blob = pack_marw_bytes(merged, snapshot_version=next_ver)
            self._save_local_marw(profile_id, marw_blob, next_ver, is_anchor=True)

            return {
                "ok": True,
                "backend": self.backend_name,
                "trainSec": train_sec,
                "snapshotVersion": next_ver,
                "marwBase64": base64.b64encode(marw_blob).decode("ascii"),
                "metrics": {
                    "finalLoss": round(final_loss, 5),
                    "alignmentLoss": round(aux.get("alignmentLoss", 0.0), 5),
                    "infonceLoss": round(aux.get("infonceLoss", 0.0), 5),
                    "infoNceMargin": round(aux.get("infoNceMargin", 0.0), 5),
                    "jacobianMin": val["jacobianMin"],
                    "validatorPassed": True,
                    "zeroGateMaxAbs": val["zeroGateMaxAbs"],
                    "validateMs": val["validateMs"],
                    "stepsRun": steps,
                },
            }

    def dpo_update(
        self,
        *,
        profile_id: str,
        preferred: dict[str, Any],
        rejected: dict[str, Any],
        base_marw_base64: str | None = None,
        steps: int = 25,
    ) -> dict[str, Any]:
        """Run Closed-Form Gaussian Trajectory DPO with replay buffer + trust-region pullback."""
        with self._lock:
            steps = max(1, min(100, int(steps)))
            xp, yp, mp = _pad_or_sample_trajectory(
                preferred.get("frames", []), preferred.get("output", []), DPO_LEN
            )
            xr, yr, mr = _pad_or_sample_trajectory(
                rejected.get("frames", []), rejected.get("output", []), DPO_LEN
            )

            if base_marw_base64:
                blob = base64.b64decode(base_marw_base64)
                prev_ver, base_np, prev_params = base_and_params_from_marw_bytes(blob)
            else:
                local = self._load_local_marw(profile_id)
                if local is not None:
                    prev_ver, blob = local
                    _, base_np, prev_params = base_and_params_from_marw_bytes(blob)
                else:
                    prev_ver = 0
                    base_np = create_frozen_base_np()
                    prev_params = create_initial_trainable_np()

            idx = self._load_index(profile_id)
            anchor_ver = int(idx.get("anchorSnapshot", 0))
            ref_base_np = base_np
            ref_params = prev_params
            if anchor_ver > 0:
                anchor_local = self._load_local_marw(profile_id, version=anchor_ver)
                if anchor_local is not None:
                    _, anchor_base, anchor_p = base_and_params_from_marw_bytes(anchor_local[1])
                    if anchor_base["W_in"].shape == base_np["W_in"].shape:
                        ref_base_np = anchor_base
                        ref_params = anchor_p

            self._update_replay_buffer(profile_id, xp[None, :, :], yp[None, :, :], is_anchor=False)
            rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFFFFFF)
            rep_x, rep_y = self._sample_replay_batch(
                profile_id, 8, rng, xp[None, :, :], yp[None, :, :]
            )

            next_ver = prev_ver + 1
            t0 = time.perf_counter()

            if self.backend_name == "mlx" and _has_module("mlx.core"):
                cand_params, final_loss, aux = _run_mlx_dpo(
                    base_np, prev_params, ref_base_np, ref_params, xp, yp, mp, xr, yr, mr, rep_x, rep_y, steps
                )
            elif self.backend_name.startswith("torch_") and _has_module("torch"):
                torch_dev = self.backend_name.split("_", 1)[1]
                cand_params, final_loss, aux = _run_torch_dpo(
                    base_np, prev_params, ref_base_np, ref_params, xp, yp, mp, xr, yr, mr, rep_x, rep_y, steps, torch_dev
                )
            else:
                cand_params, final_loss, aux = self._run_numpy_dpo(
                    base_np, prev_params, ref_base_np, ref_params, xp, yp, mp, xr, yr, mr, rep_x, rep_y, steps
                )

            update_sec = round(time.perf_counter() - t0, 4)
            probe_x = np.concatenate([xp[None, :, :], rep_x], axis=0)
            val = validate_candidate_np(
                base_np, cand_params, prev_params, probe_x, enforce_trust_region=True
            )
            if not val["validatorPassed"]:
                raise WorkerError(
                    422,
                    "MARW_DPO_VALIDATOR_FAILED",
                    "DPO update failed pre-deploy validator safety gates.",
                    detail=str({k: v for k, v in val.items() if k != "params"}),
                )

            merged = merge_params_np(base_np, val["params"])
            marw_blob = pack_marw_bytes(merged, snapshot_version=next_ver)
            self._save_local_marw(profile_id, marw_blob, next_ver, is_anchor=False)

            return {
                "ok": True,
                "backend": self.backend_name,
                "updateSec": update_sec,
                "snapshotVersion": next_ver,
                "marwBase64": base64.b64encode(marw_blob).decode("ascii"),
                "metrics": {
                    "finalLoss": round(final_loss, 5),
                    "dpoLoss": round(aux.get("dpoLoss", 0.0), 5),
                    "replayLoss": round(aux.get("replayLoss", 0.0), 5),
                    "klLoss": round(aux.get("klLoss", 0.0), 5),
                    "jacobianMin": val["jacobianMin"],
                    "zeroGateMaxAbs": val["zeroGateMaxAbs"],
                    "maxDeltaOutput": val["maxDeltaOutput"],
                    "validateMs": val["validateMs"],
                    "validatorPassed": True,
                    "stepsRun": steps,
                },
            }
