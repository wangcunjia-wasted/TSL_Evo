"""Section 81/82 Stage 1 Engineering Dry-Run: Cached Exact RLS + 4-Arm Evolution (A/B/C/D) on Old Dev 15 Pairs.

STRICT SCOPE NOTE (§81.2 #3 & §82 opening):
- Uses ONLY the original old dev 15 pairs (music_dev_5 + demand_10, B=15s, 30 streams) as an
  ENGINEERING DRY-RUN & VERIFICATION before acquiring clean recording-disjoint train/val/blind audio.
- 8 sealed cc0_music test tracks, B1, and retired §72/§76/§80 sets remain completely untouched.

Exact §82.3 Protocol Implemented:
- Parameterization: theta_0 = r * u, u in S^7, 0 <= r <= 8, x = log2(1 + 8*r) in [0, log2(65)], r = (2^x - 1) / 8.
- Exact RLS identity: theta_t(theta_0) = A_t^{-1} q_t + 10 A_t^{-1} theta_0, A_t = 10 I + S_t.
  Cached per eligible candidate (t, c):
    c0(t, c) = phi^T A_t^{-1} q_t   (scalar)
    v(t, c)  = 10 A_t^{-1} phi      (8-vec)
    phi(t,c) = phi_8                (8-vec, for Arm B static & C_frozen)
    g(t, c)  = e_base(t+5) - e_cand(t+5) (raw MSE gain, evaluated ONLY for scoring, NEVER as input!)
- Arms (10 paired seeds 8201..8210, 400 evals each for B/C/D):
    * A: Zero prior (theta_0 = 0) + Online RLS
    * B: Static evolved direction (r=1 fixed, never updates; shares initial 20 directions with C/D)
    * C: Evolved birth prior (u, x) + Online RLS (top-4 elites x 5 offspring x 19 gens + 20 init = 400)
    * D: Matched-budget Random Search + Online RLS (shares initial 20 with C + 380 fresh draws = 400)
    * C_frozen: Same final theta_0 from C with online updates turned OFF (zero extra search!)
    * References: original 5C (base) & W10+saved.
- All 8 §82.3 #4 verification checks (including clean-process WAV end-to-end verification via subprocess!).
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import tracemalloc
from typing import Any

import numpy as np

from audit_return_did import A_DUR_SEC, FADE_SEC, P_DUR_SEC, join_crossfade
from audit_return_replication import B_LONG_SEC, build_window_slices, to_clean_frame_span
from audit_s77_online_rls import (
    FEAT_CLIP,
    L2_REG,
    MIN_EVID,
    RLS_DIM,
    RLS_FEAT_NAMES,
    SCALE_FLOOR,
    SCALE_WIN,
    TARGET_CLIP,
    OnlineRLSState,
    build_rls_phi8,
)
from audit_saved_and_selector import W10_CFG, VersionedSlot
from features_v1 import InstrumentedShadow
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
OUT_JSON = V1_OUT_DIR / "s82_dryrun_evo_audit.json"
EXPORT_THETA0_JSON = V1_OUT_DIR / "s82_dryrun_theta0_export.json"
CURVE_SVG = V1_OUT_DIR / "s82_dryrun_cum_err_curve.svg"

SEEDS = tuple(range(8201, 8211))  # 10 paired seeds 8201..8210
X_MAX = math.log2(65.0)           # r in [0, 8] -> x = log2(1 + 8*r) in [0, log2(65)]
POP_INIT = 20
N_ELITES = 4
N_OFFSPRING = 5
N_GENS = 19                       # 20 + 19 * 4 * 5 = 400 exact evaluations!
TOTAL_BUDGET = POP_INIT + N_GENS * N_ELITES * N_OFFSPRING
DIR_MUT_STD = 0.15
X_MUT_STD = 0.50


def x_to_r(x: float) -> float:
    return (2.0 ** float(x) - 1.0) / 8.0


def reflect_interval(val: float, lo: float, hi: float) -> float:
    span = hi - lo
    while val < lo or val > hi:
        if val < lo:
            val = lo + (lo - val)
        if val > hi:
            val = hi - (val - hi)
        if span <= 0:
            return lo
    return float(val)


def normalize_u(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        u = np.zeros_like(v)
        u[0] = 1.0
        return u
    return v / n


def sample_initial_candidates(seed: int, n: int) -> list[tuple[np.ndarray, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        u = normalize_u(rng.standard_normal(RLS_DIM))
        x = float(rng.uniform(0.0, X_MAX))
        out.append((u, x))
    return out


def run_exact_online_prior_rollout(
    chain: Stage6M2Chain,
    enc,
    theta_0: np.ndarray,
    *,
    online_update: bool = True,
    zero_reward_q: bool = False,
) -> dict:
    """Reference exact end-to-end online RLS rollout starting from A_0 = 10 I, b_0 = 10 theta_0, theta = theta_0."""
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON

    model = InstrumentedShadow(
        enc.prior, enc.base_penalty, HORIZON, chain.gate,
        stages=FIT_STAGES, preview=chain.preview, trim=False, archive=True, block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_pred = np.zeros((T, 32), dtype=np.float32)
    out_pred = np.zeros((T, 32), dtype=np.float32)
    chosen_cid: list[str | None] = [None] * T

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    # Exact §81.2 #1 birth initialization: A_0 = 10 I, b_0 = 10 theta_0, theta = theta_0
    rls = OnlineRLSState(RLS_DIM, L2_REG)
    th0 = np.asarray(theta_0, dtype=np.float64).copy()
    rls.b = L2_REG * th0
    rls.theta = th0.copy()

    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()
    scores_trace: dict[int, list[tuple[str, float]]] = {}

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        base_settled_err = None
        if base_inflight and base_inflight[0][0] == t - HORIZON:
            _, bp_old = base_inflight.popleft()
            base_settled_err = float(np.mean(np.square(bp_old - target_t)))
            base_settled_ring.append(base_settled_err)

        if base_settled_err is not None:
            all_settling = list(snap_slots) + ([live_saved_slot] if live_saved_slot is not None else []) + retired_saved_slots
            for sl in all_settling:
                while sl.inflight and sl.inflight[0][0] < t - HORIZON:
                    sl.inflight.popleft()
                if sl.inflight and sl.inflight[0][0] == t - HORIZON:
                    _, cp_old = sl.inflight.popleft()
                    e_cand = float(np.mean(np.square(cp_old - target_t)))
                    sl.paired_errors.append((e_cand, base_settled_err))
                    if len(sl.paired_errors) > W10_CFG.evid_win:
                        sl.paired_errors.popleft()

        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            if online_update:
                e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
                phis_b, yrels_b = [], []
                for _, phi8_old, cp_old_rls in batch_items:
                    e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                    y_rel = 0.0 if zero_reward_q else float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                    phis_b.append(phi8_old)
                    yrels_b.append(y_rel)
                rls.update_batch(phis_b, yrels_b)

        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
        base_mode_now = str(model.readout)
        base_inflight.append((t, bp_now))

        if len(model.snapshots) > n_snaps_before:
            for s_idx in range(n_snaps_before, len(model.snapshots)):
                snap_slots.append(VersionedSlot(cid=f"snap:{s_idx}", available_at=t, delta=model.snapshots[s_idx].delta.astype(np.float64).copy(), is_live_saved=False))

        if len(model.writes) > n_writes_before:
            if live_saved_slot is not None:
                live_saved_slot.retired_at = t
                retired_saved_slots.append(live_saved_slot)
                live_saved_slot = None
            if model.saved is not None and model.saved.stats.count > 0:
                saved_ver_counter += 1
                live_saved_slot = VersionedSlot(cid=f"saved:v{saved_ver_counter}", available_at=t, delta=model.saved.delta.astype(np.float64).copy(), is_live_saved=True)
        elif live_saved_slot is None and model.saved is not None and model.saved.stats.count > 0:
            saved_ver_counter += 1
            live_saved_slot = VersionedSlot(cid=f"saved:v{saved_ver_counter}", available_at=t, delta=model.saved.delta.astype(np.float64).copy(), is_live_saved=True)

        cand_preds_now: dict[str, np.ndarray] = {}
        eligible_slots: list[VersionedSlot] = []
        seen_deltas: list[np.ndarray] = []

        for sl in snap_slots:
            if base_mode_now == "saved" and model.saved is not None and model.saved.stats.count > 0:
                if float(np.max(np.abs(sl.delta - model.saved.delta))) <= 1e-12:
                    continue
            if any(float(np.max(np.abs(sl.delta - dp))) <= 1e-12 for dp in seen_deltas):
                continue
            cp_now = key_t @ (enc.prior + sl.delta)
            sl.inflight.append((t, cp_now))
            cand_preds_now[sl.cid] = cp_now
            eligible_slots.append(sl)
            seen_deltas.append(sl.delta)

        if live_saved_slot is not None and model.saved is not None and model.saved.stats.count > 0 and base_mode_now != "saved":
            if not any(float(np.max(np.abs(live_saved_slot.delta - dp))) <= 1e-12 for dp in seen_deltas):
                cp_now = key_t @ (enc.prior + live_saved_slot.delta)
                live_saved_slot.inflight.append((t, cp_now))
                cand_preds_now[live_saved_slot.cid] = cp_now
                eligible_slots.append(live_saved_slot)
                seen_deltas.append(live_saved_slot.delta)

        scale_t = max(float(np.mean(base_settled_ring)) if base_settled_ring else SCALE_FLOOR, SCALE_FLOOR)
        ready_items = []
        for sl in eligible_slots:
            if len(sl.paired_errors) >= MIN_EVID:
                cp_now = cand_preds_now[sl.cid]
                phi8 = build_rls_phi8(sl, cp_now, bp_now, base_mode_now, scale_t)
                ready_items.append((sl.cid, phi8, cp_now))
        if ready_items:
            rls_pending.append((t, scale_t, bp_now.copy(), ready_items))

        ch = None
        if ready_items:
            best_sc = 0.0
            sc_list = []
            for cid, phi8, _ in ready_items:
                sc = rls.score(phi8)
                sc_list.append((cid, sc))
                if sc > best_sc:
                    best_sc = sc
                    ch = cid
            if t < t_end:
                scores_trace[t] = sc_list

        chosen_cid[t] = ch
        out_pred[t] = base_pred[t] if ch is None else cand_preds_now[ch].astype(np.float32)

    y_fut = enc.targets[cutoff + HORIZON : t_end + HORIZON].astype(np.float64)
    mse_base_f = np.mean(np.square(base_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)
    mse_out_f = np.mean(np.square(out_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)
    return {
        "base_pred": base_pred,
        "out_pred": out_pred,
        "chosen_cid": chosen_cid,
        "mse_base_life": float(np.mean(mse_base_f)),
        "mse_out_life": float(np.mean(mse_out_f)),
        "mse_base_per_frame": mse_base_f,
        "mse_out_per_frame": mse_out_f,
        "scores_trace": scores_trace,
    }


def build_cached_stream(chain: Stage6M2Chain, enc, a2_clean_f: int, stream_id: str) -> dict:
    """Build exact §82.3 #4 read-only causal cache for fast millisecond replay of ANY theta_0 (and W10+saved)."""
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON
    n_life = t_end - cutoff

    model = InstrumentedShadow(
        enc.prior, enc.base_penalty, HORIZON, chain.gate,
        stages=FIT_STAGES, preview=chain.preview, trim=False, archive=True, block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_pred = np.zeros((T, 32), dtype=np.float32)
    w10_out = np.zeros((T, 32), dtype=np.float32)
    w10_ch: list[str | None] = [None] * T
    w10_active: str | None = None

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    # Shared S_t and q_t (independent of theta_0!)
    A_t = np.eye(RLS_DIM, dtype=np.float64) * L2_REG
    q_t = np.zeros((RLS_DIM,), dtype=np.float64)
    A_inv = np.eye(RLS_DIM, dtype=np.float64) / L2_REG
    theta_zero = np.zeros((RLS_DIM,), dtype=np.float64)

    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

    # Compact flat arrays over all ready-candidate entries across [cutoff, t_end)
    frame_rel_indices: list[int] = []  # frame offset in [0, n_life)
    row_starts = [0]
    cids_flat: list[str] = []
    c0_list: list[float] = []          # phi^T A_t^{-1} q_t
    v_list: list[np.ndarray] = []      # 10 A_t^{-1} phi
    phi_list: list[np.ndarray] = []    # phi_8 (for static B & C_frozen)
    gain_list: list[float] = []        # raw MSE gain = e_base - e_cand

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        base_settled_err = None
        if base_inflight and base_inflight[0][0] == t - HORIZON:
            _, bp_old = base_inflight.popleft()
            base_settled_err = float(np.mean(np.square(bp_old - target_t)))
            base_settled_ring.append(base_settled_err)

        if base_settled_err is not None:
            all_settling = list(snap_slots) + ([live_saved_slot] if live_saved_slot is not None else []) + retired_saved_slots
            for sl in all_settling:
                while sl.inflight and sl.inflight[0][0] < t - HORIZON:
                    sl.inflight.popleft()
                if sl.inflight and sl.inflight[0][0] == t - HORIZON:
                    _, cp_old = sl.inflight.popleft()
                    e_cand = float(np.mean(np.square(cp_old - target_t)))
                    sl.paired_errors.append((e_cand, base_settled_err))
                    if len(sl.paired_errors) > W10_CFG.evid_win:
                        sl.paired_errors.popleft()

        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
            w = 1.0 / float(len(batch_items))
            for _, phi8_old, cp_old_rls in batch_items:
                e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                A_t += w * np.outer(phi8_old, phi8_old)
                q_t += w * y_rel * phi8_old
            A_inv = np.linalg.inv(A_t)
            theta_zero = np.linalg.solve(A_t, q_t)

        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
        base_mode_now = str(model.readout)
        base_inflight.append((t, bp_now))

        if len(model.snapshots) > n_snaps_before:
            for s_idx in range(n_snaps_before, len(model.snapshots)):
                snap_slots.append(VersionedSlot(cid=f"snap:{s_idx}", available_at=t, delta=model.snapshots[s_idx].delta.astype(np.float64).copy(), is_live_saved=False))

        if len(model.writes) > n_writes_before:
            if live_saved_slot is not None:
                live_saved_slot.retired_at = t
                retired_saved_slots.append(live_saved_slot)
                if w10_active == live_saved_slot.cid:
                    w10_active = None
                live_saved_slot = None
            if model.saved is not None and model.saved.stats.count > 0:
                saved_ver_counter += 1
                live_saved_slot = VersionedSlot(cid=f"saved:v{saved_ver_counter}", available_at=t, delta=model.saved.delta.astype(np.float64).copy(), is_live_saved=True)
        elif live_saved_slot is None and model.saved is not None and model.saved.stats.count > 0:
            saved_ver_counter += 1
            live_saved_slot = VersionedSlot(cid=f"saved:v{saved_ver_counter}", available_at=t, delta=model.saved.delta.astype(np.float64).copy(), is_live_saved=True)

        cand_preds_now: dict[str, np.ndarray] = {}
        eligible_slots: list[VersionedSlot] = []
        seen_deltas: list[np.ndarray] = []

        for sl in snap_slots:
            if base_mode_now == "saved" and model.saved is not None and model.saved.stats.count > 0:
                if float(np.max(np.abs(sl.delta - model.saved.delta))) <= 1e-12:
                    continue
            if any(float(np.max(np.abs(sl.delta - dp))) <= 1e-12 for dp in seen_deltas):
                continue
            cp_now = key_t @ (enc.prior + sl.delta)
            sl.inflight.append((t, cp_now))
            cand_preds_now[sl.cid] = cp_now
            eligible_slots.append(sl)
            seen_deltas.append(sl.delta)

        if live_saved_slot is not None and model.saved is not None and model.saved.stats.count > 0 and base_mode_now != "saved":
            if not any(float(np.max(np.abs(live_saved_slot.delta - dp))) <= 1e-12 for dp in seen_deltas):
                cp_now = key_t @ (enc.prior + live_saved_slot.delta)
                live_saved_slot.inflight.append((t, cp_now))
                cand_preds_now[live_saved_slot.cid] = cp_now
                eligible_slots.append(live_saved_slot)
                seen_deltas.append(live_saved_slot.delta)

        # W10+saved baseline decision
        if not eligible_slots:
            ch_w = None
        else:
            best_in_cid, best_in_err, active_ok = None, float("inf"), False
            for sl in eligible_slots:
                if len(sl.paired_errors) < W10_CFG.min_evid:
                    continue
                arr = np.asarray(sl.paired_errors, dtype=np.float64)
                m_c, m_b, wf = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1])), float(np.mean(arr[:, 0] < arr[:, 1]))
                if sl.cid == w10_active and m_c <= W10_CFG.ratio_stay * m_b:
                    active_ok = True
                if m_c <= W10_CFG.ratio_in * m_b and wf >= W10_CFG.min_win_frac and m_c < best_in_err:
                    best_in_err, best_in_cid = m_c, sl.cid
            ch_w = best_in_cid if best_in_cid is not None else (w10_active if (active_ok and w10_active in cand_preds_now) else None)
        w10_active = ch_w
        w10_ch[t] = ch_w
        w10_out[t] = base_pred[t] if ch_w is None else cand_preds_now[ch_w].astype(np.float32)

        scale_t = max(float(np.mean(base_settled_ring)) if base_settled_ring else SCALE_FLOOR, SCALE_FLOOR)
        ready_items = []
        for sl in eligible_slots:
            if len(sl.paired_errors) >= MIN_EVID:
                cp_now = cand_preds_now[sl.cid]
                phi8 = build_rls_phi8(sl, cp_now, bp_now, base_mode_now, scale_t)
                ready_items.append((sl.cid, phi8, cp_now))
        if ready_items:
            rls_pending.append((t, scale_t, bp_now.copy(), ready_items))
            if t < t_end:
                y_fut = enc.targets[t + HORIZON].astype(np.float64)
                e_b_fut = float(np.mean(np.square(bp_now.astype(np.float32).astype(np.float64) - y_fut)))
                frame_rel_indices.append(t - cutoff)
                for cid, phi8, cp_now in ready_items:
                    e_c_fut = float(np.mean(np.square(cp_now.astype(np.float32).astype(np.float64) - y_fut)))
                    cids_flat.append(cid)
                    c0_list.append(float(np.dot(phi8, theta_zero)))
                    v_list.append(L2_REG * (A_inv @ phi8))
                    phi_list.append(phi8)
                    gain_list.append(e_b_fut - e_c_fut)
                row_starts.append(len(c0_list))

    y_fut_all = enc.targets[cutoff + HORIZON : t_end + HORIZON].astype(np.float64)
    mse_base_f = np.mean(np.square(base_pred[cutoff:t_end].astype(np.float64) - y_fut_all), axis=1)
    mse_w10_f = np.mean(np.square(w10_out[cutoff:t_end].astype(np.float64) - y_fut_all), axis=1)

    n_ready_frames = len(frame_rel_indices)
    first_ready_rel = frame_rel_indices[0] if n_ready_frames > 0 else None
    max_m = max((row_starts[i + 1] - row_starts[i] for i in range(n_ready_frames)), default=0)

    # Pack into padded (n_ready_frames, max_m) dense arrays for blazing-fast vectorized evaluation!
    if n_ready_frames > 0:
        c0_pad = np.full((n_ready_frames, max_m), -1e30, dtype=np.float64)
        v_pad = np.zeros((n_ready_frames, max_m, RLS_DIM), dtype=np.float64)
        phi_pad = np.zeros((n_ready_frames, max_m, RLS_DIM), dtype=np.float64)
        gain_pad = np.zeros((n_ready_frames, max_m), dtype=np.float64)
        valid_mask = np.zeros((n_ready_frames, max_m), dtype=bool)
        cid_grid: list[list[str | None]] = [[None] * max_m for _ in range(n_ready_frames)]
        for i in range(n_ready_frames):
            s, e = row_starts[i], row_starts[i + 1]
            m = e - s
            c0_pad[i, :m] = c0_list[s:e]
            v_pad[i, :m, :] = v_list[s:e]
            phi_pad[i, :m, :] = phi_list[s:e]
            gain_pad[i, :m] = gain_list[s:e]
            valid_mask[i, :m] = True
            for j in range(m):
                cid_grid[i][j] = cids_flat[s + j]
    else:
        c0_pad = np.zeros((0, 0), dtype=np.float64)
        v_pad = np.zeros((0, 0, RLS_DIM), dtype=np.float64)
        phi_pad = np.zeros((0, 0, RLS_DIM), dtype=np.float64)
        gain_pad = np.zeros((0, 0), dtype=np.float64)
        valid_mask = np.zeros((0, 0), dtype=bool)
        cid_grid = []

    return {
        "stream_id": stream_id,
        "cutoff": cutoff,
        "t_end": t_end,
        "n_life": n_life,
        "a2_rel": a2_clean_f - cutoff,
        "first_ready_rel": first_ready_rel,
        "n_ready_frames": n_ready_frames,
        "frame_rel_indices": np.asarray(frame_rel_indices, dtype=np.int32),
        "c0_pad": c0_pad,
        "v_pad": v_pad,
        "phi_pad": phi_pad,
        "gain_pad": gain_pad,
        "valid_mask": valid_mask,
        "cid_grid": cid_grid,
        "mse_base_f": mse_base_f,
        "mse_w10_f": mse_w10_f,
        "mse_base_life": float(np.mean(mse_base_f)),
        "mse_w10_life": float(np.mean(mse_w10_f)),
        "w10_ch": w10_ch[cutoff:t_end],
    }


def replay_cached_stream(
    cs: dict,
    theta_0: np.ndarray,
    *,
    mode: str = "online",  # "online" | "static" | "zero_q"
    need_choices: bool = True,
) -> tuple[float, np.ndarray, list[str | None], int]:
    """Millisecond exact replay of theta_0 over cached stream.
    Returns (full_life_mse, gain_per_frame_array, chosen_cid_life, near_zero_score_count).
    """
    n_life = cs["n_life"]
    if cs["n_ready_frames"] == 0:
        return cs["mse_base_life"], np.zeros((n_life,), dtype=np.float64), ([None] * n_life if need_choices else []), 0

    th0 = np.asarray(theta_0, dtype=np.float64)
    if mode == "online":
        scores = cs["c0_pad"] + np.tensordot(cs["v_pad"], th0, axes=([2], [0]))
    elif mode == "static":
        scores = np.tensordot(cs["phi_pad"], th0, axes=([2], [0]))
    elif mode == "zero_q":
        scores = np.tensordot(cs["v_pad"], th0, axes=([2], [0]))
    else:
        raise ValueError(mode)

    scores = np.where(cs["valid_mask"], scores, -np.inf)
    idx_ar = np.arange(cs["n_ready_frames"])
    best_j = np.argmax(scores, axis=1)
    best_sc = scores[idx_ar, best_j]
    inv = best_sc > 0.0
    chosen_gains = np.where(inv, cs["gain_pad"][idx_ar, best_j], 0.0)
    mse_out_life = cs["mse_base_life"] - float(np.sum(chosen_gains)) / float(n_life)
    if not need_choices:
        return mse_out_life, np.empty((0,), dtype=np.float64), [], 0

    near_zero = int(np.sum(cs["valid_mask"] & (np.abs(scores) < 1e-11)))
    gain_f = np.zeros((n_life,), dtype=np.float64)
    gain_f[cs["frame_rel_indices"]] = chosen_gains
    ch_life: list[str | None] = [None] * n_life
    fidx = cs["frame_rel_indices"]
    cgrid = cs["cid_grid"]
    for i in range(cs["n_ready_frames"]):
        if inv[i]:
            ch_life[int(fidx[i])] = cgrid[i][int(best_j[i])]

    return mse_out_life, gain_f, ch_life, near_zero


def eval_objective_fast(
    music_pairs: list[tuple[dict, dict]],
    demand_pairs: list[tuple[dict, dict]],
    theta_0: np.ndarray,
    *,
    mode: str = "online",
) -> float:
    """§81.2 #3 unique primary objective: full-life standardized spectral MSE, domain-equal-weighted, seen/unseen equal-weighted."""
    def dom_mse(pairs: list[tuple[dict, dict]]) -> float:
        tot = 0.0
        for cs_s, cs_u in pairs:
            ms, _, _, _ = replay_cached_stream(cs_s, theta_0, mode=mode, need_choices=False)
            mu, _, _, _ = replay_cached_stream(cs_u, theta_0, mode=mode, need_choices=False)
            tot += 0.5 * (ms + mu)
        return tot / float(len(pairs))

    return 0.5 * (dom_mse(music_pairs) + dom_mse(demand_pairs))


def run_evolution_seed(
    seed: int,
    music_pairs: list[tuple[dict, dict]],
    demand_pairs: list[tuple[dict, dict]],
) -> dict:
    """Exact §82.3 #1–#2 evolution for B (static r=1), C (evolved theta_0 + online), D (matched-budget random + online)."""
    init_20 = sample_initial_candidates(seed, POP_INIT)

    def eval_list(cands: list[tuple[np.ndarray, float]], mode: str, fixed_r1: bool = False) -> list[dict]:
        rows = []
        for idx, (u, x) in enumerate(cands):
            r = 1.0 if fixed_r1 else x_to_r(x)
            th = r * u
            obj = eval_objective_fast(music_pairs, demand_pairs, th, mode=mode)
            rows.append({"cid": idx, "u": u, "x": x, "r": r, "theta": th, "obj": obj})
        return rows

    # Shared initial 20 candidates across C & D (and shared directions for B)
    b_all = eval_list(init_20, mode="static", fixed_r1=True)
    c_all = eval_list(init_20, mode="online", fixed_r1=False)
    d_all = [dict(row) for row in c_all]  # exact shared initial 20!

    def run_es(pool_all: list[dict], mode: str, fixed_r1: bool, rng_seed: int) -> tuple[list[dict], list[dict]]:
        rng = np.random.default_rng(rng_seed)
        gen_radius_stats = []
        next_cid = len(pool_all)
        for gen in range(1, N_GENS + 1):
            # Historical top-4 elites (tie-break by earlier cid!)
            elites = sorted(pool_all, key=lambda d: (d["obj"], d["cid"]))[:N_ELITES]
            new_gen = []
            for el in elites:
                for _ in range(N_OFFSPRING):
                    u_new = normalize_u(el["u"] + DIR_MUT_STD * rng.standard_normal(RLS_DIM))
                    if fixed_r1:
                        x_new, r_new = el["x"], 1.0
                    else:
                        x_new = reflect_interval(el["x"] + X_MUT_STD * float(rng.standard_normal()), 0.0, X_MAX)
                        r_new = x_to_r(x_new)
                    th_new = r_new * u_new
                    obj_new = eval_objective_fast(music_pairs, demand_pairs, th_new, mode=mode)
                    rec = {"cid": next_cid, "u": u_new, "x": x_new, "r": r_new, "theta": th_new, "obj": obj_new}
                    next_cid += 1
                    new_gen.append(rec)
            pool_all.extend(new_gen)
            rs = [d["r"] for d in new_gen]
            best_now = min(pool_all, key=lambda d: (d["obj"], d["cid"]))
            gen_radius_stats.append({
                "gen": gen,
                "evals": len(pool_all),
                "best_obj": round(best_now["obj"], 6),
                "best_r": round(best_now["r"], 4),
                "gen_r_median": round(float(np.median(rs)), 4),
                "gen_r_max": round(float(max(rs)), 4),
            })
        return pool_all, gen_radius_stats

    b_all, _ = run_es(b_all, mode="static", fixed_r1=True, rng_seed=seed + 10000)
    c_all, c_gen_stats = run_es(c_all, mode="online", fixed_r1=False, rng_seed=seed + 20000)

    # Arm D: 380 fresh independent draws from exact same initial distribution
    rng_d = np.random.default_rng(seed + 30000)
    for k in range(TOTAL_BUDGET - POP_INIT):
        u = normalize_u(rng_d.standard_normal(RLS_DIM))
        x = float(rng_d.uniform(0.0, X_MAX))
        r = x_to_r(x)
        th = r * u
        obj = eval_objective_fast(music_pairs, demand_pairs, th, mode="online")
        d_all.append({"cid": POP_INIT + k, "u": u, "x": x, "r": r, "theta": th, "obj": obj})

    assert len(b_all) == len(c_all) == len(d_all) == TOTAL_BUDGET

    def checkpoints(pool_all: list[dict]) -> dict[str, float]:
        out = {}
        for k in (20, 100, 200, 400):
            best = min(pool_all[:k], key=lambda d: (d["obj"], d["cid"]))
            out[str(k)] = round(best["obj"], 6)
        return out

    best_b = min(b_all, key=lambda d: (d["obj"], d["cid"]))
    best_c = min(c_all, key=lambda d: (d["obj"], d["cid"]))
    best_d = min(d_all, key=lambda d: (d["obj"], d["cid"]))
    top4_c = sorted(c_all, key=lambda d: (d["obj"], d["cid"]))[:4]

    return {
        "seed": seed,
        "checkpoints": {"B": checkpoints(b_all), "C": checkpoints(c_all), "D": checkpoints(d_all)},
        "best_B": {"cid": best_b["cid"], "obj": round(best_b["obj"], 6), "r": 1.0, "theta": [round(float(x), 6) for x in best_b["theta"]]},
        "best_C": {"cid": best_c["cid"], "obj": round(best_c["obj"], 6), "r": round(best_c["r"], 5), "x": round(best_c["x"], 5), "theta": [round(float(x), 6) for x in best_c["theta"]]},
        "best_D": {"cid": best_d["cid"], "obj": round(best_d["obj"], 6), "r": round(best_d["r"], 5), "theta": [round(float(x), 6) for x in best_d["theta"]]},
        "top4_C_radii": [round(x["r"], 4) for x in top4_c],
        "c_gen_stats_tail": c_gen_stats[-5:],
        "best_B_theta_raw": best_b["theta"],
        "best_C_theta_raw": best_c["theta"],
        "best_D_theta_raw": best_d["theta"],
    }


def detailed_arm_diagnostics(
    music_pairs: list[tuple[dict, dict]],
    demand_pairs: list[tuple[dict, dict]],
    theta_0: np.ndarray,
    *,
    mode: str = "online",
    ref_zero_choices: dict[str, list[str | None]] | None = None,
) -> dict:
    """Compute window breakdowns (first 2s after first eligible, pre-return, p02, post-p02, full life),
    switches, divergence vs A / C_frozen / q_t=0, and cumulative error diff curve."""
    all_doms = (("music_dev_5", music_pairs), ("demand_10", demand_pairs))
    dom_out = {}
    div_vs_zero_list, div_vs_froz_list, div_vs_zeroq_list = [], [], []
    cum_curves = []

    for dom_name, pairs in all_doms:
        pair_rows = []
        for cs_s, cs_u in pairs:
            side_res = {}
            for skey, cs in (("seen", cs_s), ("unseen", cs_u)):
                mse_life, g_f, ch_life, nz = replay_cached_stream(cs, theta_0, mode=mode)
                n_life = cs["n_life"]
                mse_out_f = cs["mse_base_f"] - g_f
                a2_rel = cs["a2_rel"]
                fr_rel = cs["first_ready_rel"]

                # Windows
                w_first2s = slice(fr_rel, min(fr_rel + 50, n_life)) if fr_rel is not None else slice(0, 0)
                w_pre_ret = slice(0, a2_rel)
                w_p02 = slice(a2_rel, min(a2_rel + 50, n_life))
                w_post_p02 = slice(min(a2_rel + 50, n_life), n_life)
                w_life = slice(0, n_life)

                def win_stats(sl: slice) -> dict:
                    if sl.stop <= sl.start:
                        return {"mse_base": 0.0, "mse_out": 0.0, "gain": 0.0, "n": 0}
                    mb = float(np.mean(cs["mse_base_f"][sl]))
                    mo = float(np.mean(mse_out_f[sl]))
                    return {"mse_base": mb, "mse_out": mo, "gain": mb - mo, "n": sl.stop - sl.start}

                sw = sum(1 for i in range(1, n_life) if ch_life[i] != ch_life[i - 1])
                # Verify zero difference before first_ready_rel!
                if fr_rel is not None and fr_rel > 0:
                    assert float(np.max(np.abs(g_f[:fr_rel]))) == 0.0

                # Decision divergence rates on ready frames (matching §82.2 definition!)
                if cs["n_ready_frames"] > 0 and mode == "online":
                    fidx = cs["frame_rel_indices"]
                    if ref_zero_choices is not None:
                        rz = ref_zero_choices[cs["stream_id"]]
                        div_vs_zero_list.append(float(np.mean([ch_life[int(i)] != rz[int(i)] for i in fidx])))
                    _, _, ch_frz, _ = replay_cached_stream(cs, theta_0, mode="static")
                    _, _, ch_zq, _ = replay_cached_stream(cs, theta_0, mode="zero_q")
                    div_vs_froz_list.append(float(np.mean([ch_life[int(i)] != ch_frz[int(i)] for i in fidx])))
                    div_vs_zeroq_list.append(float(np.mean([ch_life[int(i)] != ch_zq[int(i)] for i in fidx])))

                cum_curves.append(np.cumsum(g_f))
                side_res[skey] = {
                    "first_2s_after_ready": win_stats(w_first2s),
                    "pre_return": win_stats(w_pre_ret),
                    "return_p02": win_stats(w_p02),
                    "post_p02": win_stats(w_post_p02),
                    "full_life": win_stats(w_life),
                    "switches": sw,
                    "near_zero_scores": nz,
                    "ch_life": ch_life,
                }
            pair_rows.append({"pair_id": cs_s["stream_id"].replace("_seen", ""), "seen": side_res["seen"], "unseen": side_res["unseen"]})

        # Aggregate domain windows
        def agg_w(wk: str) -> dict:
            # For first_2s_after_ready, average over pairs with at least 1 stream having n>0, else include all with 0.0 (keep 0-cand in main!)
            mb_l, mo_l, g_l = [], [], []
            for p in pair_rows:
                mb_l.append(0.5 * (p["seen"][wk]["mse_base"] + p["unseen"][wk]["mse_base"]))
                mo_l.append(0.5 * (p["seen"][wk]["mse_out"] + p["unseen"][wk]["mse_out"]))
                g_l.append(0.5 * (p["seen"][wk]["gain"] + p["unseen"][wk]["gain"]))
            mb_m, mo_m, g_m = float(np.mean(mb_l)), float(np.mean(mo_l)), float(np.mean(g_l))
            rel_pct = (100.0 * g_m / mb_m) if mb_m > 1e-12 else 0.0
            lmo_g = float(np.mean([v for i, v in enumerate(g_l) if i != int(np.argmax(g_l))])) if len(g_l) > 1 else g_m
            wtl = f"{sum(v > 1e-9 for v in g_l)}/{sum(abs(v) <= 1e-9 for v in g_l)}/{sum(v < -1e-9 for v in g_l)}"
            return {
                "mse_base": round(mb_m, 6),
                "mse_out": round(mo_m, 6),
                "gain_abs": round(g_m, 6),
                "gain_rel_pct": round(rel_pct, 3),
                "wtl": wtl,
                "lmo_gain": round(lmo_g, 6),
                "worst_pair_gain": round(float(min(g_l)), 6),
            }

        dom_out[dom_name] = {
            "first_2s_after_ready": agg_w("first_2s_after_ready"),
            "pre_return": agg_w("pre_return"),
            "return_p02": agg_w("return_p02"),
            "post_p02": agg_w("post_p02"),
            "full_life": agg_w("full_life"),
            "mean_switches": round(float(np.mean([0.5 * (p["seen"]["switches"] + p["unseen"]["switches"]) for p in pair_rows])), 2),
            "per_pair_life_gain": {p["pair_id"]: round(0.5 * (p["seen"]["full_life"]["gain"] + p["unseen"]["full_life"]["gain"]), 6) for p in pair_rows},
        }

    # Mean cumulative gain curve across all 30 streams (truncated to common min length)
    min_len = min(len(c) for c in cum_curves)
    mean_cum = np.mean(np.asarray([c[:min_len] for c in cum_curves]), axis=0)
    return {
        "domains": dom_out,
        "equal_domain_life_mse": round(0.5 * (dom_out["music_dev_5"]["full_life"]["mse_out"] + dom_out["demand_10"]["full_life"]["mse_out"]), 6),
        "equal_domain_life_gain": round(0.5 * (dom_out["music_dev_5"]["full_life"]["gain_abs"] + dom_out["demand_10"]["full_life"]["gain_abs"]), 6),
        "divergence_rates": {
            "vs_zero_prior": round(float(np.mean(div_vs_zero_list)), 4) if div_vs_zero_list else None,
            "vs_same_prior_frozen": round(float(np.mean(div_vs_froz_list)), 4) if div_vs_froz_list else None,
            "vs_same_prior_zero_q": round(float(np.mean(div_vs_zeroq_list)), 4) if div_vs_zeroq_list else None,
        },
        "mean_cum_curve": mean_cum,  # stripped before JSON
    }


def run_all_8_verification_tests(chain: Stage6M2Chain, enc_a, cs_a: dict, enc_pcaf, cs_pcaf: dict) -> dict:
    """§82.3 #4: Verify zero, non-zero, boundary r=0/8, static B, tie/near-zero, no-cand stream, cross-stream reset."""
    # 1) Zero prior parity
    th_zero = np.zeros(RLS_DIM, dtype=np.float64)
    ex0 = run_exact_online_prior_rollout(chain, enc_a, th_zero, online_update=True)
    c_mse0, c_g0, c_ch0, nz0 = replay_cached_stream(cs_a, th_zero, mode="online")
    d_mse0 = abs(ex0["mse_out_life"] - c_mse0)
    assert d_mse0 < 1e-12 and ex0["chosen_cid"][cs_a["cutoff"]:cs_a["t_end"]] == c_ch0

    # 2) Non-zero prior parity (r = 1.5)
    rng = np.random.default_rng(8201)
    th_nz = 1.5 * normalize_u(rng.standard_normal(RLS_DIM))
    ex_nz = run_exact_online_prior_rollout(chain, enc_a, th_nz, online_update=True)
    c_msenz, _, c_chnz, _ = replay_cached_stream(cs_a, th_nz, mode="online")
    d_msenz = abs(ex_nz["mse_out_life"] - c_msenz)
    assert d_msenz < 1e-12 and ex_nz["chosen_cid"][cs_a["cutoff"]:cs_a["t_end"]] == c_chnz

    # 3) Boundary r = 8.0 parity & q_t = 0 parity
    th_r8 = 8.0 * normalize_u(rng.standard_normal(RLS_DIM))
    ex_r8 = run_exact_online_prior_rollout(chain, enc_a, th_r8, online_update=True)
    c_mser8, _, c_chr8, _ = replay_cached_stream(cs_a, th_r8, mode="online")
    assert abs(ex_r8["mse_out_life"] - c_mser8) < 1e-12 and ex_r8["chosen_cid"][cs_a["cutoff"]:cs_a["t_end"]] == c_chr8

    ex_zq = run_exact_online_prior_rollout(chain, enc_a, th_r8, online_update=True, zero_reward_q=True)
    c_msezq, _, c_chzq, _ = replay_cached_stream(cs_a, th_r8, mode="zero_q")
    assert abs(ex_zq["mse_out_life"] - c_msezq) < 1e-12 and ex_zq["chosen_cid"][cs_a["cutoff"]:cs_a["t_end"]] == c_chzq

    # 4) Static Arm B parity
    u_st = normalize_u(rng.standard_normal(RLS_DIM))
    ex_st = run_exact_online_prior_rollout(chain, enc_a, u_st, online_update=False)
    c_msest, _, c_chst, _ = replay_cached_stream(cs_a, u_st, mode="static")
    assert abs(ex_st["mse_out_life"] - c_msest) < 1e-12 and ex_st["chosen_cid"][cs_a["cutoff"]:cs_a["t_end"]] == c_chst

    # 5) Critical tie / near-zero score deterministic check (exact 0.0 score must NOT invoke!)
    syn_cs = {
        "n_life": 3, "n_ready_frames": 2, "frame_rel_indices": np.asarray([0, 2], dtype=np.int32),
        "c0_pad": np.asarray([[0.0, 0.0], [0.5, 0.5]], dtype=np.float64),
        "v_pad": np.zeros((2, 2, RLS_DIM), dtype=np.float64),
        "phi_pad": np.zeros((2, 2, RLS_DIM), dtype=np.float64),
        "gain_pad": np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64),
        "valid_mask": np.asarray([[True, True], [True, True]], dtype=bool),
        "cid_grid": [["c0", "c1"], ["c0", "c1"]],
        "mse_base_life": 1.0,
    }
    _, syn_g, syn_ch, syn_nz = replay_cached_stream(syn_cs, th_zero, mode="online")
    assert syn_ch[0] is None and syn_ch[2] == "c0" and syn_nz == 2  # exact 0 does not invoke; exact tie picks earlier slot c0!

    # 6) No-candidate stream (demand_pcafeter) exact 0.0 diff vs base across ALL modes
    assert cs_pcaf["n_ready_frames"] == 0
    for md, th in (("online", th_zero), ("online", th_r8), ("static", u_st)):
        m_p, g_p, ch_p, _ = replay_cached_stream(cs_pcaf, th, mode=md)
        assert m_p == cs_pcaf["mse_base_life"] and float(np.max(np.abs(g_p))) == 0.0 and all(x is None for x in ch_p)

    # 7) Cross-stream reset parity
    ex_nz2 = run_exact_online_prior_rollout(chain, enc_a, th_nz, online_update=True)
    assert abs(ex_nz["mse_out_life"] - ex_nz2["mse_out_life"]) == 0.0 and ex_nz["chosen_cid"] == ex_nz2["chosen_cid"]

    return {
        "pass": True,
        "zero_prior_mse_diff": float(f"{d_mse0:.3e}"),
        "nonzero_r1p5_mse_diff": float(f"{d_msenz:.3e}"),
        "boundary_r8_mse_diff": float(f"{abs(ex_r8['mse_out_life'] - c_mser8):.3e}"),
        "zero_q_mse_diff": float(f"{abs(ex_zq['mse_out_life'] - c_msezq):.3e}"),
        "static_armB_mse_diff": float(f"{abs(ex_st['mse_out_life'] - c_msest):.3e}"),
        "tie_and_exact_zero_ok": True,
        "no_candidate_pcafeter_ok": True,
        "cross_stream_reset_ok": True,
        "zero_prior_near_zero_scores": nz0,
    }


def save_cumulative_curve_svg(curves: dict[str, np.ndarray], first_ready_mean: int, a2_rel_mean: int, out_svg: Path) -> None:
    """Zero-dependency vector SVG cumulative MSE reduction curve from birth to end of life (§81.2 #4)."""
    n = min(len(v) for v in curves.values())
    t_sec = np.arange(n) * (HOP / float(SR)) + (FIRST_OUTPUT * HOP / float(SR))
    t_min, t_max = float(t_sec[0]), float(t_sec[-1])
    y_min = min(0.0, min(float(np.min(v[:n])) for v in curves.values()))
    y_max = max(0.1, max(float(np.max(v[:n])) for v in curves.values())) * 1.08

    W, H = 960, 480
    ML, MR, MT, MB = 72, 24, 42, 54
    PW, PH = W - ML - MR, H - MT - MB

    def sx(t: float) -> float:
        return ML + (t - t_min) / max(t_max - t_min, 1e-6) * PW

    def sy(y: float) -> float:
        return MT + (1.0 - (y - y_min) / max(y_max - y_min, 1e-6)) * PH

    styles = {
        "W10_plus_saved": ("#666666", "6,4", 2.0),
        "A_ZeroPrior_Online": ("#1f77b4", "", 2.2),
        "B_Evolved_Static": ("#ff7f0e", "8,3,2,3", 2.0),
        "C_Evolved_Prior_Online": ("#d62728", "", 2.8),
        "C_SamePrior_Frozen": ("#9467bd", "3,3", 2.0),
        "D_RandomSearch_Online": ("#2ca02c", "6,3", 2.0),
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{W/2:.1f}" y="26" text-anchor="middle" font-size="15" font-weight="bold" fill="#222">Section 82 Dry-Run (Old Dev 30 Streams): Cumulative MSE Reduction vs Original 5C</text>',
        f'<rect x="{ML}" y="{MT}" width="{PW}" height="{PH}" fill="none" stroke="#cccccc" stroke-width="1"/>',
    ]
    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        lines.append(f'<line x1="{ML}" y1="{yp:.1f}" x2="{ML+PW}" y2="{yp:.1f}" stroke="#eeeeee" stroke-width="1"/>')
        lines.append(f'<text x="{ML-8}" y="{yp+4:.1f}" text-anchor="end" font-size="11" fill="#555">{yv:.1f}</text>')
    for tv in range(0, int(t_max) + 1, 10):
        if tv < t_min:
            continue
        xp = sx(float(tv))
        lines.append(f'<line x1="{xp:.1f}" y1="{MT}" x2="{xp:.1f}" y2="{MT+PH}" stroke="#eeeeee" stroke-width="1"/>')
        lines.append(f'<text x="{xp:.1f}" y="{MT+PH+18}" text-anchor="middle" font-size="11" fill="#555">{tv}s</text>')
    # Zero line + first eligible + return A2 markers
    lines.append(f'<line x1="{ML}" y1="{sy(0.0):.1f}" x2="{ML+PW}" y2="{sy(0.0):.1f}" stroke="#999999" stroke-width="1"/>')
    t_fr = first_ready_mean * (HOP / float(SR)) + (FIRST_OUTPUT * HOP / float(SR))
    t_a2 = a2_rel_mean * (HOP / float(SR)) + (FIRST_OUTPUT * HOP / float(SR))
    lines.append(f'<line x1="{sx(t_fr):.1f}" y1="{MT}" x2="{sx(t_fr):.1f}" y2="{MT+PH}" stroke="#444444" stroke-dasharray="3,3" stroke-width="1.4"/>')
    lines.append(f'<text x="{sx(t_fr)+4:.1f}" y="{MT+15}" font-size="10.5" fill="#333">1st eligible (~{t_fr:.1f}s)</text>')
    lines.append(f'<line x1="{sx(t_a2):.1f}" y1="{MT}" x2="{sx(t_a2):.1f}" y2="{MT+PH}" stroke="#111111" stroke-dasharray="5,4" stroke-width="1.4"/>')
    lines.append(f'<text x="{sx(t_a2)+4:.1f}" y="{MT+15}" font-size="10.5" fill="#111">Return A2 (~{t_a2:.1f}s)</text>')

    # Downsample step=3 for crisp compact SVG path
    step = 3
    for label, arr in curves.items():
        col, dash, lw = styles[label]
        pts = " ".join(f"{sx(float(t_sec[i])):.1f},{sy(float(arr[i])):.1f}" for i in range(0, n, step))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{lw}"{da} points="{pts}"/>')

    # Legend box
    lx, ly = ML + 14, MT + 30
    lines.append(f'<rect x="{lx}" y="{ly}" width="215" height="{len(curves)*20+10}" fill="#ffffff" fill-opacity="0.88" stroke="#dddddd"/>')
    for idx, (label, arr) in enumerate(curves.items()):
        col, dash, lw = styles[label]
        yy = ly + 16 + idx * 20
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx+8}" y1="{yy-4}" x2="{lx+34}" y2="{yy-4}" stroke="{col}" stroke-width="{lw}"{da}/>')
        lines.append(f'<text x="{lx+40}" y="{yy}" font-size="11" fill="#222">{label} ({arr[n-1]:+.2f})</text>')

    lines.append(f'<text x="{ML+PW/2:.1f}" y="{H-12}" text-anchor="middle" font-size="12" fill="#222">Time from birth (seconds)</text>')
    lines.append(f'<text x="18" y="{MT+PH/2:.1f}" text-anchor="middle" font-size="12" fill="#222" transform="rotate(-90 18 {MT+PH/2:.1f})">Cumulative MSE reduction (higher = better)</text>')
    lines.append("</svg>")
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    tracemalloc.start()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]
    music_dev = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"]))
                 for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [(f"demand_{d['scene_code'].lower()}", load_wav_16k_mono(d["path"])) for d in demand]

    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    b_n = int(round(B_LONG_SEC * SR))

    # Build cached trajectories for all 15 old dev pairs (30 streams)
    t_cache0 = time.perf_counter()
    cached_by_dom: dict[str, list[tuple[dict, dict]]] = {"music_dev_5": [], "demand_10": []}
    enc_cc09_s = None
    enc_pcaf_s = None
    cs_cc09_s = None
    cs_pcaf_s = None

    for dom_name, pool, a1_off, a2_off, bc_off in (
        ("music_dev_5", music_dev, 5 * SR, 50 * SR, 10 * SR),
        ("demand_10", demand_10, 10 * SR, 150 * SR, 10 * SR),
    ):
        N = len(pool)
        for i in range(N):
            name_a, wav_a = pool[i]
            _, wav_b = pool[(i + 1) % N]
            _, wav_c = pool[(i + 2) % N]
            _, wav_p = pool[(i + 3) % N]
            ws, sp_s = join_crossfade([wav_p[:p_n], wav_a[a1_off:a1_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            wu, sp_u = join_crossfade([wav_p[:p_n], wav_c[bc_off:bc_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            enc_s = chain.encode_wave(ws)
            enc_u = chain.encode_wave(wu)
            a2_f = max(to_clean_frame_span(sp_s[3])[0], FIRST_OUTPUT + HORIZON)
            cs_s = build_cached_stream(chain, enc_s, a2_f, f"{name_a}_seen")
            cs_u = build_cached_stream(chain, enc_u, a2_f, f"{name_a}_unseen")
            cached_by_dom[dom_name].append((cs_s, cs_u))
            if name_a == "cc0_09":
                enc_cc09_s, cs_cc09_s = enc_s, cs_s
            if name_a == "demand_pcafeter":
                enc_pcaf_s, cs_pcaf_s = enc_s, cs_s

    cache_sec = round(time.perf_counter() - t_cache0, 2)
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    print(f"[CACHE] Built 30 cached streams in {cache_sec}s (peak Python mem={peak_mem_bytes/1e6:.1f} MB)", flush=True)

    # 1) All 8 §82.3 #4 verification checks
    unit_res = run_all_8_verification_tests(chain, enc_cc09_s, cs_cc09_s, enc_pcaf_s, cs_pcaf_s)
    print(f"[VERIFY 7/7 CACHE TESTS PASSED] {unit_res}", flush=True)

    music_pairs = cached_by_dom["music_dev_5"]
    demand_pairs = cached_by_dom["demand_10"]

    # Reference baselines
    base_obj = 0.5 * (
        float(np.mean([0.5 * (s["mse_base_life"] + u["mse_base_life"]) for s, u in music_pairs]))
        + float(np.mean([0.5 * (s["mse_base_life"] + u["mse_base_life"]) for s, u in demand_pairs]))
    )
    w10_obj = 0.5 * (
        float(np.mean([0.5 * (s["mse_w10_life"] + u["mse_w10_life"]) for s, u in music_pairs]))
        + float(np.mean([0.5 * (s["mse_w10_life"] + u["mse_w10_life"]) for s, u in demand_pairs]))
    )
    arm_a_obj = eval_objective_fast(music_pairs, demand_pairs, np.zeros(RLS_DIM), mode="online")
    print(f"[BASELINES] original_5C={base_obj:.6f} | W10+saved={w10_obj:.6f} | Arm_A(ZeroPrior+Online)={arm_a_obj:.6f}", flush=True)

    # 2) Run 10 paired seeds 8201..8210 (B/C/D x 400 evals each = 12,000 total stream-set evals!)
    t_evo0 = time.perf_counter()
    seed_results = []
    for sd in SEEDS:
        sr = run_evolution_seed(sd, music_pairs, demand_pairs)
        seed_results.append(sr)
        print(
            f"  [seed {sd}] B={sr['best_B']['obj']:.6f} | C={sr['best_C']['obj']:.6f}(r={sr['best_C']['r']:.3f}) | D={sr['best_D']['obj']:.6f}(r={sr['best_D']['r']:.3f})",
            flush=True,
        )
    evo_sec = round(time.perf_counter() - t_evo0, 2)
    print(f"[EVO] 10 seeds x 3 arms x 400 evals completed in {evo_sec}s!", flush=True)

    # Compute zero-prior choice reference map for divergence rate checks
    ref_zero_choices: dict[str, list[str | None]] = {}
    for s, u in music_pairs + demand_pairs:
        _, _, chs, _ = replay_cached_stream(s, np.zeros(RLS_DIM), mode="online")
        _, _, chu, _ = replay_cached_stream(u, np.zeros(RLS_DIM), mode="online")
        ref_zero_choices[s["stream_id"]] = chs
        ref_zero_choices[u["stream_id"]] = chu

    # Pick representative median-seed champion (or seed 8201 deterministic export for dry-run e2e verification!)
    # Aggregate across 10 seeds first:
    def agg_seeds(key: str) -> dict:
        vals = [sr[key]["obj"] for sr in seed_results]
        rs = [sr[key]["r"] for sr in seed_results]
        return {
            "mean_obj": round(float(np.mean(vals)), 6),
            "std_obj": round(float(np.std(vals)), 6),
            "median_obj": round(float(np.median(vals)), 6),
            "min_obj": round(float(min(vals)), 6),
            "max_obj": round(float(max(vals)), 6),
            "mean_r": round(float(np.mean(rs)), 4),
            "median_r": round(float(np.median(rs)), 4),
            "radii_all10": [round(r, 4) for r in rs],
        }

    # Budget checkpoints across 10 seeds
    ckpt_summary = {}
    for arm_k in ("B", "C", "D"):
        ckpt_summary[arm_k] = {
            str(b): round(float(np.mean([sr["checkpoints"][arm_k][str(b)] for sr in seed_results])), 6)
            for b in (20, 100, 200, 400)
        }

    # Detailed arm diagnostics for seed 8201 (deterministic dry-run export) AND 10-seed average of C_frozen
    c_frozen_objs = [eval_objective_fast(music_pairs, demand_pairs, sr["best_C_theta_raw"], mode="static") for sr in seed_results]
    c_vs_d_diffs = [sr["best_D"]["obj"] - sr["best_C"]["obj"] for sr in seed_results]  # positive = C lower MSE than D!
    c_vs_b_diffs = [sr["best_B"]["obj"] - sr["best_C"]["obj"] for sr in seed_results]
    c_vs_cfroz_diffs = [cf - sr["best_C"]["obj"] for cf, sr in zip(c_frozen_objs, seed_results)]

    # Export seed-8201 Arm C theta_0 for clean-process end-to-end WAV verification (§81.2 #4 & §82.3 #4)
    exp_sr = seed_results[0]  # deterministic seed 8201 (NO cherry-picking best seed!)
    diag_A = detailed_arm_diagnostics(music_pairs, demand_pairs, np.zeros(RLS_DIM), mode="online", ref_zero_choices=ref_zero_choices)
    diag_B = detailed_arm_diagnostics(music_pairs, demand_pairs, exp_sr["best_B_theta_raw"], mode="static", ref_zero_choices=ref_zero_choices)
    diag_C = detailed_arm_diagnostics(music_pairs, demand_pairs, exp_sr["best_C_theta_raw"], mode="online", ref_zero_choices=ref_zero_choices)
    diag_Cf = detailed_arm_diagnostics(music_pairs, demand_pairs, exp_sr["best_C_theta_raw"], mode="static", ref_zero_choices=ref_zero_choices)
    diag_D = detailed_arm_diagnostics(music_pairs, demand_pairs, exp_sr["best_D_theta_raw"], mode="online", ref_zero_choices=ref_zero_choices)

    # Build W10+saved cumulative curve too
    w10_cums = [np.cumsum(cs["mse_base_f"] - cs["mse_w10_f"]) for pair in (music_pairs + demand_pairs) for cs in pair]
    min_l = min(len(x) for x in w10_cums)
    w10_mean_cum = np.mean(np.asarray([x[:min_l] for x in w10_cums]), axis=0)

    first_ready_vals = [cs["first_ready_rel"] for pair in (music_pairs + demand_pairs) for cs in pair if cs["first_ready_rel"] is not None]
    a2_rel_vals = [cs["a2_rel"] for pair in (music_pairs + demand_pairs) for cs in pair]
    save_cumulative_curve_svg(
        {
            "W10_plus_saved": w10_mean_cum,
            "A_ZeroPrior_Online": diag_A["mean_cum_curve"],
            "B_Evolved_Static": diag_B["mean_cum_curve"],
            "C_Evolved_Prior_Online": diag_C["mean_cum_curve"],
            "C_SamePrior_Frozen": diag_Cf["mean_cum_curve"],
            "D_RandomSearch_Online": diag_D["mean_cum_curve"],
        },
        int(round(float(np.mean(first_ready_vals)))),
        int(round(float(np.mean(a2_rel_vals)))),
        CURVE_SVG,
    )

    export_payload = {
        "export_version": "s82_dryrun_theta0_v1",
        "scope_warning": "ENGINEERING DRY-RUN ON OLD DEV 15 PAIRS ONLY — NOT A BLIND DEPLOYMENT SCORE.",
        "seed": exp_sr["seed"],
        "feature_names": list(RLS_FEAT_NAMES),
        "r": exp_sr["best_C"]["r"],
        "u": [round(float(x), 8) for x in (exp_sr["best_C_theta_raw"] / max(exp_sr["best_C"]["r"], 1e-12))],
        "theta_0": [float(x) for x in exp_sr["best_C_theta_raw"]],
        "rls_config": {
            "l2_reg": L2_REG,
            "scale_floor": SCALE_FLOOR,
            "scale_win": SCALE_WIN,
            "feat_clip": FEAT_CLIP,
            "target_clip": TARGET_CLIP,
            "min_evid": MIN_EVID,
            "forgetting_factor": 1.0,
            "hysteresis": False,
        },
        "expected_cached_equal_domain_mse": diag_C["equal_domain_life_mse"],
        "expected_cached_music_mse": diag_C["domains"]["music_dev_5"]["full_life"]["mse_out"],
        "expected_cached_demand_mse": diag_C["domains"]["demand_10"]["full_life"]["mse_out"],
        "code_sha256_prefix": {
            **code_digests(),
            "audit_s82_evo_dryrun.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
    }
    EXPORT_THETA0_JSON.write_text(json.dumps(export_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3) Clean-process end-to-end WAV verification via fresh subprocess (§81.2 #4 & §82.3 #4)!
    verify_script = ROOT / "verify_theta0_clean_e2e.py"
    e2e_proc = subprocess.run(
        [sys.executable, str(verify_script), str(EXPORT_THETA0_JSON)],
        capture_output=True, text=True, check=True,
    )
    e2e_res = json.loads(e2e_proc.stdout.strip().splitlines()[-1])
    print(f"[CLEAN-PROCESS E2E WAV VERIFY PASSED] {e2e_res}", flush=True)

    # Strip heavy numpy arrays before saving JSON
    for d_obj in (diag_A, diag_B, diag_C, diag_Cf, diag_D):
        d_obj.pop("mean_cum_curve", None)
    for sr in seed_results:
        sr.pop("best_B_theta_raw", None)
        sr.pop("best_C_theta_raw", None)
        sr.pop("best_D_theta_raw", None)

    report = {
        "audit_version": "s82_engineering_dryrun_old_dev_v1",
        "scope_note": "Engineering dry-run on old dev 15 pairs ONLY (role reuse present; NOT final generalization score).",
        "code_sha256_prefix": export_payload["code_sha256_prefix"],
        "protocol": {
            "seeds": list(SEEDS),
            "budget_per_arm_per_seed": TOTAL_BUDGET,
            "pop_init": POP_INIT,
            "elites": N_ELITES,
            "offspring": N_OFFSPRING,
            "gens": N_GENS,
            "r_bounds": [0.0, 8.0],
            "x_bounds": [0.0, round(X_MAX, 6)],
            "dir_mut_std": DIR_MUT_STD,
            "x_mut_std": X_MUT_STD,
            "l2_reg": L2_REG,
        },
        "runtime_and_memory": {
            "cache_build_30_streams_sec": cache_sec,
            "evo_10seeds_x_1200_evals_sec": evo_sec,
            "peak_python_mem_mb": round(peak_mem_bytes / 1e6, 2),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "verification_tests": unit_res,
        "clean_process_e2e_wav_verify": e2e_res,
        "baselines_equal_domain_life_mse": {
            "original_5C": round(base_obj, 6),
            "W10_plus_saved": round(w10_obj, 6),
            "Arm_A_ZeroPrior_Online": round(arm_a_obj, 6),
        },
        "ten_seed_summary": {
            "Arm_B_Static": agg_seeds("best_B"),
            "Arm_C_Evolved_Online": agg_seeds("best_C"),
            "Arm_C_SamePrior_Frozen_mean": round(float(np.mean(c_frozen_objs)), 6),
            "Arm_D_RandomSearch_Online": agg_seeds("best_D"),
            "checkpoints_mean_10seeds": ckpt_summary,
            "paired_10seed_diffs": {
                "A_minus_C_mean": round(float(np.mean([arm_a_obj - sr["best_C"]["obj"] for sr in seed_results])), 6),
                "B_minus_C_mean": round(float(np.mean(c_vs_b_diffs)), 6),
                "B_minus_C_wins_C": int(sum(v > 1e-9 for v in c_vs_b_diffs)),
                "Cfrozen_minus_C_mean": round(float(np.mean(c_vs_cfroz_diffs)), 6),
                "Cfrozen_minus_C_wins_C": int(sum(v > 1e-9 for v in c_vs_cfroz_diffs)),
                "D_minus_C_mean": round(float(np.mean(c_vs_d_diffs)), 6),
                "D_minus_C_wins_C": int(sum(v > 1e-9 for v in c_vs_d_diffs)),
            },
        },
        "seed8201_detailed_diagnostics": {
            "A_ZeroPrior_Online": diag_A,
            "B_Evolved_Static": diag_B,
            "C_Evolved_Prior_Online": diag_C,
            "C_SamePrior_Frozen": diag_Cf,
            "D_RandomSearch_Online": diag_D,
        },
        "per_seed": seed_results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE in {report['runtime_and_memory']['total_elapsed_sec']}s! Saved {OUT_JSON} and {CURVE_SVG}", flush=True)


if __name__ == "__main__":
    main()
