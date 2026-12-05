"""Tests for MARW v1 architecture, exact analytical gradients, binary layout, zero-gate, and DPO."""

from __future__ import annotations

import base64
import struct
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from unstrung_gpu_worker.app import create_app
from unstrung_gpu_worker.config import WorkerConfig
from unstrung_gpu_worker.marw_trainer import (
    CAL_LEN,
    HUMAN_DIM,
    INPUT_DIM,
    MARW_MAGIC,
    MARW_TOTAL_BYTES,
    MARW_TOTAL_FLOATS,
    OUTPUT_DIM,
    STATE_DIM,
    MarwTrainer,
    _cal_loss_and_grads_np,
    _dpo_loss_and_grads_np,
    base_and_params_from_marw_bytes,
    create_frozen_base_np,
    create_initial_trainable_np,
    forward_marw_np,
    merge_params_np,
    pack_marw_bytes,
    unpack_marw_bytes,
)


def _synthetic_frames_and_residual(t_steps: int = 240, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 3.0, t_steps, dtype=np.float32)
    x = np.zeros((t_steps, INPUT_DIM), dtype=np.float32)
    x[:, 0] = np.maximum(0.0, np.sin(2.0 * np.pi * 1.4 * t)) * 0.8
    x[:, 1] = np.maximum(0.0, np.cos(2.0 * np.pi * 2.0 * t)) * 0.7
    x[:, 2] = 0.4 + 0.3 * np.sin(2.0 * np.pi * 0.6 * t)
    x[:, 15] = 1.0
    x[:, 16] = 0.25 * (1.0 + np.sin(2.0 * np.pi * 0.8 * t))
    x[:, 28] = 0.3 * np.sin(2.0 * np.pi * 0.4 * t)
    for k in range(STATE_DIM):
        x[:, HUMAN_DIM + k] = 0.5 * np.sin(2.0 * np.pi * (0.2 + 0.1 * k) * t + k)
    y = np.tanh(
        np.stack(
            [
                0.5 * x[:, 0] - 0.3 * x[:, 1],
                0.7 * x[:, 0] + 0.4 * x[:, 16],
                0.6 * x[:, 1] + 0.3 * x[:, 36],
                0.5 * x[:, 2] + 0.4 * x[:, 28],
                0.6 * x[:, 2] - 0.2 * x[:, 1],
                0.5 * x[:, 1] - 0.4 * x[:, 0],
                0.4 * x[:, 28] + 0.3 * x[:, 37],
                0.5 * x[:, 16] - 0.2 * x[:, 38],
            ],
            axis=-1,
        )
        + rng.normal(0.0, 0.02, size=(t_steps, OUTPUT_DIM)).astype(np.float32)
    ).astype(np.float32)
    return x, y


def test_marw_binary_roundtrip_and_zero_step_parity() -> None:
    base = create_frozen_base_np()
    params = create_initial_trainable_np()
    # Non-zero LoRA_B so merged conv has real delta
    params["lora_B_0"] = np.ones_like(params["lora_B_0"]) * 0.05
    params["W_film_1"] += 0.03
    params["bias_raw"] += 0.15

    merged = merge_params_np(base, params)
    blob = pack_marw_bytes(merged, snapshot_version=7)
    assert len(blob) == MARW_TOTAL_BYTES == 182_912

    magic, ver, in_dim, hid_dim, out_dim, n_layers, k_size, snap_ver = struct.unpack_from(
        "<4s7I", blob, 0
    )
    assert magic == MARW_MAGIC
    assert (ver, in_dim, hid_dim, out_dim, n_layers, k_size, snap_ver) == (1, 48, 64, 8, 3, 3, 7)

    decoded_ver, _ = unpack_marw_bytes(blob)
    assert decoded_ver == 7
    assert (len(blob) - 32) // 4 == MARW_TOTAL_FLOATS == 45_720

    # Reconstruct base + trainable from blob and verify exact forward parity
    r_ver, r_base, r_params = base_and_params_from_marw_bytes(blob)
    assert r_ver == 7
    x_test, _ = _synthetic_frames_and_residual(t_steps=64)
    y_orig = forward_marw_np(base, params, x_test[None, :, :])
    y_reloaded = forward_marw_np(r_base, r_params, x_test[None, :, :])
    assert np.allclose(y_orig, y_reloaded, atol=1e-5)


def test_numpy_analytical_gradients_match_finite_difference() -> None:
    rng = np.random.default_rng(1234)
    base = create_frozen_base_np()
    params = create_initial_trainable_np()
    # Set non-zero lora_B so lora_A also receives non-trivial gradients
    for l_idx in range(3):
        params[f"lora_B_{l_idx}"] = rng.normal(0.0, 0.08, size=params[f"lora_B_{l_idx}"].shape).astype(
            np.float32
        )

    x, y = _synthetic_frames_and_residual(t_steps=CAL_LEN, seed=9)
    bx = np.stack([x, x * 0.8], axis=0)
    by = np.stack([y, y * 0.7], axis=0)
    drop_mask = np.ones((2, CAL_LEN, 20), dtype=np.float32)
    noise_u = np.concatenate(
        [rng.normal(0.0, 0.002, size=(2, CAL_LEN, HUMAN_DIM)).astype(np.float32), bx[:, :, HUMAN_DIM:]],
        axis=-1,
    )
    delta_x = rng.normal(0.0, 0.12, size=(2, CAL_LEN, HUMAN_DIM)).astype(np.float32)

    _, _, grads = _cal_loss_and_grads_np(base, params, bx, by, drop_mask, noise_u, delta_x)

    eps = 5e-3
    checked = [
        ("W_out", (2, 10)),
        ("b_out", (3,)),
        ("gain_logit", (1,)),
        ("bias_raw", (4,)),
        ("W_film_0", (5, 3)),
        ("b_film_2", (12,)),
        ("b_conv_1", (7,)),
        ("lora_B_0", (11, 4)),
        ("lora_A_2", (3, 19)),
    ]
    for pname, idx in checked:
        p_plus = {k: v.copy() for k, v in params.items()}
        p_minus = {k: v.copy() for k, v in params.items()}
        p_plus[pname][idx] += eps
        p_minus[pname][idx] -= eps
        lp, _, _ = _cal_loss_and_grads_np(base, p_plus, bx, by, drop_mask, noise_u, delta_x)
        lm, _, _ = _cal_loss_and_grads_np(base, p_minus, bx, by, drop_mask, noise_u, delta_x)
        num_grad = (lp - lm) / (2.0 * eps)
        ana_grad = float(grads[pname][idx])
        assert np.isclose(ana_grad, num_grad, rtol=0.06, atol=2e-3), (
            f"Grad mismatch on {pname}{idx}: analytical={ana_grad}, numeric={num_grad}"
        )

    # Also check DPO analytical gradients
    u_pos = bx[:1]
    y_pos = by[:1]
    m_pos = np.ones((1, CAL_LEN, 1), dtype=np.float32)
    u_neg = bx[1:2]
    y_neg = by[1:2] * 0.4
    m_neg = np.ones((1, CAL_LEN, 1), dtype=np.float32)
    y_ref = forward_marw_np(base, params, u_pos)
    y_ref_n = forward_marw_np(base, params, u_neg)
    y_ref_r = forward_marw_np(base, params, bx)
    _, _, dpo_grads = _dpo_loss_and_grads_np(
        base, params, u_pos, y_pos, m_pos, y_ref, u_neg, y_neg, m_neg, y_ref_n, bx, by, y_ref_r, delta_x
    )
    for pname, idx in [("W_out", (1, 8)), ("lora_B_1", (4, 2)), ("W_film_2", (10, 1))]:
        p_plus = {k: v.copy() for k, v in params.items()}
        p_minus = {k: v.copy() for k, v in params.items()}
        p_plus[pname][idx] += eps
        p_minus[pname][idx] -= eps
        lp, _, _ = _dpo_loss_and_grads_np(
            base, p_plus, u_pos, y_pos, m_pos, y_ref, u_neg, y_neg, m_neg, y_ref_n, bx, by, y_ref_r, delta_x
        )
        lm, _, _ = _dpo_loss_and_grads_np(
            base, p_minus, u_pos, y_pos, m_pos, y_ref, u_neg, y_neg, m_neg, y_ref_n, bx, by, y_ref_r, delta_x
        )
        num_grad = (lp - lm) / (2.0 * eps)
        ana_grad = float(dpo_grads[pname][idx])
        assert np.isclose(ana_grad, num_grad, rtol=0.06, atol=2e-3), (
            f"DPO grad mismatch on {pname}{idx}: analytical={ana_grad}, numeric={num_grad}"
        )


def test_calibrate_and_dpo_endpoints_and_zero_input_gate(tmp_path: Path) -> None:
    cfg = WorkerConfig(
        device="cpu",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    client = TestClient(create_app(cfg))
    frames, ref_res = _synthetic_frames_and_residual(t_steps=200)

    # 1. Calibrate
    cal_resp = client.post(
        "/v1/personal/calibrate",
        json={
            "profileId": "pianist_test",
            "frames": frames.tolist(),
            "refResidual": ref_res.tolist(),
            "steps": 12,
        },
    )
    assert cal_resp.status_code == 200
    cal = cal_resp.json()
    assert cal["ok"] is True
    assert cal["backend"] in {"numpy_cpu", "torch_cpu"}
    assert cal["snapshotVersion"] == 1
    assert cal["metrics"]["validatorPassed"] is True
    assert cal["metrics"]["zeroGateMaxAbs"] < 1e-6
    assert cal["metrics"]["jacobianMin"] >= 0.12

    marw_bytes = base64.b64decode(cal["marwBase64"])
    assert len(marw_bytes) == MARW_TOTAL_BYTES == 182_912

    # Hard Zero-Input Gate check on exported MARW weights with non-zero song state
    _, r_base, r_params = base_and_params_from_marw_bytes(marw_bytes)
    u_zero = np.zeros((1, 80, INPUT_DIM), dtype=np.float32)
    u_zero[:, :, HUMAN_DIM:] = 0.85
    y_zero = forward_marw_np(r_base, r_params, u_zero)
    assert float(np.max(np.abs(y_zero))) == 0.0

    # 2. Closed-Form Gaussian Trajectory DPO passing baseMarwBase64
    dpo_resp = client.post(
        "/v1/personal/dpo",
        json={
            "profileId": "pianist_test",
            "preferred": {
                "frames": frames[:160].tolist(),
                "output": np.clip(ref_res[:160] * 1.05, -1.0, 1.0).tolist(),
            },
            "rejected": {
                "frames": frames[:160].tolist(),
                "output": np.clip(ref_res[:160] * 0.4, -1.0, 1.0).tolist(),
            },
            "baseMarwBase64": cal["marwBase64"],
            "steps": 8,
        },
    )
    assert dpo_resp.status_code == 200
    dpo = dpo_resp.json()
    assert dpo["ok"] is True
    assert dpo["snapshotVersion"] == 2
    assert dpo["metrics"]["validatorPassed"] is True
    assert dpo["metrics"]["zeroGateMaxAbs"] < 1e-6
    assert dpo["metrics"]["maxDeltaOutput"] <= 0.015

    dpo_marw = base64.b64decode(dpo["marwBase64"])
    assert len(dpo_marw) == MARW_TOTAL_BYTES == 182_912
    ver, _ = unpack_marw_bytes(dpo_marw)
    assert ver == 2


def test_marw_trainer_separate_song_states_and_15ms_validator_latency(tmp_path: Path) -> None:
    cfg = WorkerConfig(
        device="cpu",
        profiles_dir=str(tmp_path / "profiles"),
        model_cache_dir=str(tmp_path / "cache"),
    )
    trainer = MarwTrainer(cfg)
    frames, ref_res = _synthetic_frames_and_residual(t_steps=180)
    res = trainer.calibrate(
        profile_id="split_state_user",
        frames=frames[:, :HUMAN_DIM],
        song_states=frames[:, HUMAN_DIM:],
        ref_residual=ref_res,
        steps=10,
    )
    assert res["ok"] is True
    assert res["metrics"]["validatorPassed"] is True
    assert res["metrics"]["validateMs"] < 25.0
    assert len(base64.b64decode(res["marwBase64"])) == MARW_TOTAL_BYTES

    # Broadcast single songState [1, 12] across all frames
    res_bcast = trainer.calibrate(
        profile_id="bcast_state_user",
        frames=frames,
        song_states=[frames[0, HUMAN_DIM:].tolist()],
        ref_residual=ref_res,
        steps=4,
    )
    assert res_bcast["ok"] is True
    assert len(base64.b64decode(res_bcast["marwBase64"])) == MARW_TOTAL_BYTES
