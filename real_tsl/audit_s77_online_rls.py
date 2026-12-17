"""Section 77.2 Within-Life Online RLS Timing Selector & 30s Clone-Fork Control.

Strictly adheres to GPT §77.2 #1–#4 & §77.3 #2:
- Uses ONLY the original old dev 15 pairs (music_dev_5 + demand_10, B=15s, 30 continuous streams).
- Each stream is born independently from zero (theta=0, A=L2_REG*I, b=0); NO cross-stream weight transfer,
  NO source IDs or segment boundaries fed to the selector.
- Pre-locked dimensionless 8-feature RLS (zero forgetting, zero hysteresis, symmetric clipped target):
    phi_8 = [1.0, is_live_saved, base_is_prior, rel_gain_10, rel_gain_3, win_frac_10, rel_pred_div, n_evid_norm]
    scale_t = max(mean(last 10 settled base MSEs up to t), SCALE_FLOOR=1e-3)   # shared across all candidates at t
    rel_gain_10 = clip((m_b10 - m_c10) / scale_t, -5.0, 5.0)
    rel_gain_3  = clip((m_b3  - m_c3)  / scale_t, -5.0, 5.0)
    rel_pred_div = clip(sqrt(mean((cp - bp)^2)) / sqrt(scale_t), 0.0, 5.0)
    y_rel = clip((e_base - e_cand) / scale_t, -5.0, 5.0)
    Per origin frame t with M eligible candidates (n_ev >= 5): each candidate gets weight w = 1.0 / M (sum = 1.0).
    Updates occur strictly at t_now = t + HORIZON after target[t_now] arrives, BEFORE deciding at t_now.
    Retired versions' cached (phi, scale_t, pred) still train the shared RLS without polluting newer versions' local evidence.
- Three online branches + two frozen references (all evaluated in RAW original MSE):
    1) OnlineRLS_Continue  : zero-init 8-dim RLS learning continuously 0..T
    2) OnlineRLS_Frozen30s : exact clone of OnlineRLS_Continue at t=30.0s (frame 750), weights frozen for t>=750
    3) OnlineConst_Continue: zero-init 1-dim intercept-only online RLS (tests pure overall invocation rate)
    4) W10_plus_saved      : frozen §74 reference (same candidate pool & min_evid=5)
    5) Lin15_Neutral_frozen: exact frozen cross-domain weights loaded from §76 `s75_frozen_selectors.npz`
- Full §77.2 #2 & §77.3 #2 unit tests:
    1) Online RLS exact match vs batch Ridge regression on exact same prefix (<1e-11)
    2) Future audio perturbation zero-diff on outputs, choices, and RLS weights up to t_cut
    3) Candidate-order invariance inside same-origin batch (<1e-12)
    4) Cross-stream clean reset (running stream B after stream A == running stream B fresh, 0.0 diff)
    5) Pre-fork (t < 750) bit-for-bit equivalence between Continue and Frozen30s
    6) Production-path `run_pool_rollout(..., test_inject_dup_first_snap=True)` dedup test (§77.3 #2):
       dedup_skipped_count > 0 AND out_pred / eligible candidates bit-for-bit identical!
- Diagnostics (§77.2 #3–#4):
    * Primary: post_fork (t >= 750) equal-weighted seen + unseen net increment (Continue - Frozen30s & vs OnlineConst).
    * Also report primary_0_2s, full_target, full_life separately for seen & unseen streams.
    * Separate seen & unseen same-candidate, same-count timing increment (on the exact W10+saved pool).
    * Disagreement decomposition vs W10+saved: only_W10_invoked / only_Online_invoked / both_diff_cand.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from audit_return_did import A_DUR_SEC, FADE_SEC, P_DUR_SEC, join_crossfade
from audit_return_replication import (
    B_LONG_SEC,
    build_window_slices,
    to_clean_frame_span,
)
from audit_s75_blind_selector import compute_timing_increment
from audit_saved_and_selector import (
    FEAT_DIM,
    W10_CFG,
    VersionedSlot,
    compute_causal_features,
    eval_policy_windows,
    predict_selector,
    run_pool_rollout,
)
from features_v1 import InstrumentedShadow
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
FROZEN_NPZ_PATH = V1_OUT_DIR / "s75_frozen_selectors.npz"
OUT_JSON = V1_OUT_DIR / "s77_online_rls_audit.json"

# Pre-locked §77.2 #1 constants (FIXED BEFORE RUNNING — zero per-source tuning!)
RLS_FEAT_NAMES = (
    "intercept",
    "is_live_saved",
    "base_is_prior",
    "rel_gain_10",
    "rel_gain_3",
    "win_frac_10",
    "rel_pred_div",
    "n_evid_norm",
)
RLS_DIM = len(RLS_FEAT_NAMES)
SCALE_FLOOR = 1e-3
SCALE_WIN = 10
FEAT_CLIP = 5.0
TARGET_CLIP = 5.0
L2_REG = 10.0
MIN_EVID = 5
FORK_SEC = 30.0
FORK_FRAME = int(round(FORK_SEC * SR / HOP))  # 750 (30.0s, strictly inside B=15s, ~6.6s before A2!)


class OnlineRLSState:
    """Exact normal-equation Recursive Least Squares (zero-init, no forgetting, invariant to batch order)."""

    def __init__(self, dim: int, l2_reg: float = L2_REG) -> None:
        self.dim = dim
        self.l2_reg = float(l2_reg)
        self.A = np.eye(dim, dtype=np.float64) * self.l2_reg
        self.b = np.zeros((dim,), dtype=np.float64)
        self.theta = np.zeros((dim,), dtype=np.float64)
        self.n_origin_updates = 0
        self.n_cand_updates = 0

    def clone(self) -> "OnlineRLSState":
        c = OnlineRLSState(self.dim, self.l2_reg)
        c.A = self.A.copy()
        c.b = self.b.copy()
        c.theta = self.theta.copy()
        c.n_origin_updates = self.n_origin_updates
        c.n_cand_updates = self.n_cand_updates
        return c

    def update_batch(self, phis: list[np.ndarray], y_rels: list[float]) -> None:
        M = len(phis)
        if M == 0:
            return
        w = 1.0 / float(M)
        for phi, y in zip(phis, y_rels):
            p = np.asarray(phi, dtype=np.float64)
            self.A += w * np.outer(p, p)
            self.b += w * float(y) * p
        self.theta = np.linalg.solve(self.A, self.b)
        self.n_origin_updates += 1
        self.n_cand_updates += M

    def score(self, phi: np.ndarray) -> float:
        return float(np.dot(self.theta, np.asarray(phi, dtype=np.float64)))


def build_rls_phi8(
    sl: VersionedSlot,
    cp_now: np.ndarray,
    bp_now: np.ndarray,
    base_mode: str,
    scale_t: float,
) -> np.ndarray:
    """Exact §77.2 #1 dimensionless 8-dim causal feature vector shared scale_t."""
    arr = np.asarray(sl.paired_errors, dtype=np.float64)
    n_ev = len(arr)
    e_c = arr[:, 0]
    e_b = arr[:, 1]
    diffs = e_b - e_c
    d10 = float(np.mean(diffs))
    k3 = min(3, n_ev)
    d3 = float(np.mean(diffs[-k3:]))
    wf10 = float(np.mean(e_c < e_b))
    pred_div = float(np.sqrt(np.mean(np.square(cp_now - bp_now))))

    rel_g10 = float(np.clip(d10 / scale_t, -FEAT_CLIP, FEAT_CLIP))
    rel_g3 = float(np.clip(d3 / scale_t, -FEAT_CLIP, FEAT_CLIP))
    rel_div = float(np.clip(pred_div / np.sqrt(scale_t), 0.0, FEAT_CLIP))

    return np.asarray([
        1.0,
        1.0 if sl.is_live_saved else 0.0,
        1.0 if base_mode == "prior" else 0.0,
        rel_g10,
        rel_g3,
        wf10,
        rel_div,
        min(n_ev, 10) / 10.0,
    ], dtype=np.float64)


def run_online_rls_rollout(
    chain: Stage6M2Chain,
    enc,
    *,
    fork_frame: int = FORK_FRAME,
    reverse_cand_order_in_update: bool = False,
    lin15_frozen_model: dict | None = None,
) -> dict:
    """Single-pass strictly causal rollout over the exact frozen `W10+saved` pool.

    Simultaneously runs (all strictly read-only over identical candidate pool & ProgressiveShadow state):
    - W10_plus_saved (exact §74 gate)
    - OnlineRLS_Continue (zero-init 8-dim RLS, continuous update 0..T)
    - OnlineRLS_Frozen30s (cloned at fork_frame, frozen for t >= fork_frame)
    - OnlineConst_Continue (zero-init 1-dim intercept-only online RLS)
    - Lin15_Neutral_frozen (if provided, exact §76 frozen cross-domain weights)
    """
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)

    model = InstrumentedShadow(
        enc.prior,
        enc.base_penalty,
        HORIZON,
        chain.gate,
        stages=FIT_STAGES,
        preview=chain.preview,
        trim=False,
        archive=True,
        block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_pred = np.zeros((T, 32), dtype=np.float32)
    base_modes = ["unissued"] * T

    policy_keys = ["W10_plus_saved", "OnlineRLS_Continue", "OnlineRLS_Frozen30s", "OnlineConst_Continue"]
    if lin15_frozen_model is not None:
        policy_keys.append("Lin15_Neutral_frozen")

    out_preds = {k: np.zeros((T, 32), dtype=np.float32) for k in policy_keys}
    chosen_cids: dict[str, list[str | None]] = {k: [None] * T for k in policy_keys}
    switches = {k: 0 for k in policy_keys}
    prev_cid: dict[str, str | None] = {k: None for k in policy_keys}

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)

    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0
    w10_active_cid: str | None = None

    # Online RLS learners (born fresh from 0 on EVERY stream!)
    rls_cont = OnlineRLSState(RLS_DIM, L2_REG)
    rls_froz: OnlineRLSState | None = None
    rls_const = OnlineRLSState(1, L2_REG)

    # Pending eligible batches cached at origin t, settled strictly at t + HORIZON
    # Entry: (origin_t, scale_t, bp_now, list[(cid, phi8, cp_now)])
    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

    # Track update counts before/after fork & settled batch logs (for batch-ridge unit test!)
    updates_pre_fork = 0
    updates_post_fork = 0
    cand_updates_post_fork = 0
    settled_training_log: list[tuple[int, float, np.ndarray, float]] = []  # (settle_t, weight, phi8, y_rel)
    theta_at_fork: np.ndarray | None = None
    theta_at_cut1000: np.ndarray | None = None

    # Exact policy-independent candidate trace for same-candidate timing increment
    frame_candidates: list[list[dict]] = [[] for _ in range(T)]

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        # 1) Settle base & all candidate inflight predictions from origin = t - HORIZON
        base_settled_err = None
        if base_inflight and base_inflight[0][0] == t - HORIZON:
            _, bp_old = base_inflight.popleft()
            base_settled_err = float(np.mean(np.square(bp_old - target_t)))
            base_settled_ring.append(base_settled_err)

        if base_settled_err is not None:
            all_settling = list(snap_slots)
            if live_saved_slot is not None:
                all_settling.append(live_saved_slot)
            all_settling.extend(retired_saved_slots)
            for sl in all_settling:
                while sl.inflight and sl.inflight[0][0] < t - HORIZON:
                    sl.inflight.popleft()
                if sl.inflight and sl.inflight[0][0] == t - HORIZON:
                    _, cp_old = sl.inflight.popleft()
                    e_cand = float(np.mean(np.square(cp_old - target_t)))
                    sl.paired_errors.append((e_cand, base_settled_err))
                    if len(sl.paired_errors) > W10_CFG.evid_win:
                        sl.paired_errors.popleft()
                    if sl.first_settled_at is None:
                        sl.first_settled_at = t

        # 2) Clone at exact fork_frame BEFORE settling t == fork_frame (so post_fork updates start at t == fork_frame!)
        if t == fork_frame and rls_froz is None:
            rls_froz = rls_cont.clone()
            theta_at_fork = rls_cont.theta.copy()

        # 3) Settle pending online RLS batch from origin = t - HORIZON (strictly BEFORE deciding at frame t!)
        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            if reverse_cand_order_in_update:
                batch_items = list(reversed(batch_items))
            e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
            phis_b: list[np.ndarray] = []
            yrels_b: list[float] = []
            w_item = 1.0 / float(len(batch_items))
            for _, phi8_old, cp_old_rls in batch_items:
                e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                phis_b.append(phi8_old)
                yrels_b.append(y_rel)
                settled_training_log.append((t, w_item, phi8_old.copy(), y_rel))
            rls_cont.update_batch(phis_b, yrels_b)
            rls_const.update_batch([np.asarray([1.0], dtype=np.float64) for _ in phis_b], yrels_b)
            if t < fork_frame:
                updates_pre_fork += 1
            else:
                updates_post_fork += 1
                cand_updates_post_fork += len(phis_b)

        if t == 1000:
            theta_at_cut1000 = rls_cont.theta.copy()

        # 4) Advance original ProgressiveShadow strictly untouched
        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
        base_mode_now = str(model.readout)
        base_modes[t] = base_mode_now
        base_inflight.append((t, bp_now))

        # 5) Register newly archived snapshot(s) and versioned live `saved`
        if len(model.snapshots) > n_snaps_before:
            for s_idx in range(n_snaps_before, len(model.snapshots)):
                snap_slots.append(VersionedSlot(
                    cid=f"snap:{s_idx}",
                    available_at=t,
                    delta=model.snapshots[s_idx].delta.astype(np.float64).copy(),
                    is_live_saved=False,
                ))

        if len(model.writes) > n_writes_before:
            if live_saved_slot is not None:
                live_saved_slot.retired_at = t
                retired_saved_slots.append(live_saved_slot)
                if w10_active_cid == live_saved_slot.cid:
                    w10_active_cid = None
                live_saved_slot = None
            if model.saved is not None and model.saved.stats.count > 0:
                saved_ver_counter += 1
                live_saved_slot = VersionedSlot(
                    cid=f"saved:v{saved_ver_counter}",
                    available_at=t,
                    delta=model.saved.delta.astype(np.float64).copy(),
                    is_live_saved=True,
                )
        elif live_saved_slot is None and model.saved is not None and model.saved.stats.count > 0:
            saved_ver_counter += 1
            live_saved_slot = VersionedSlot(
                cid=f"saved:v{saved_ver_counter}",
                available_at=t,
                delta=model.saved.delta.astype(np.float64).copy(),
                is_live_saved=True,
            )

        # 6) Issue shadow predictions for ALL unique eligible candidates (exact §74 pool rules!)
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

        if (
            live_saved_slot is not None
            and model.saved is not None
            and model.saved.stats.count > 0
            and base_mode_now != "saved"
        ):
            if not any(float(np.max(np.abs(live_saved_slot.delta - dp))) <= 1e-12 for dp in seen_deltas):
                cp_now = key_t @ (enc.prior + live_saved_slot.delta)
                live_saved_slot.inflight.append((t, cp_now))
                cand_preds_now[live_saved_slot.cid] = cp_now
                eligible_slots.append(live_saved_slot)
                seen_deltas.append(live_saved_slot.delta)

        # Shared causal scale_t at frame t (mean of recent settled base MSEs <= t, floored at SCALE_FLOOR)
        scale_t = max(float(np.mean(base_settled_ring)) if base_settled_ring else SCALE_FLOOR, SCALE_FLOOR)

        # Build ready (n_ev >= MIN_EVID) candidates' dimensionless features & cache for t + HORIZON RLS update
        ready_items: list[tuple[str, np.ndarray, np.ndarray]] = []
        ready_slots: list[VersionedSlot] = []
        for sl in eligible_slots:
            if len(sl.paired_errors) >= MIN_EVID:
                cp_now = cand_preds_now[sl.cid]
                phi8 = build_rls_phi8(sl, cp_now, bp_now, base_mode_now, scale_t)
                ready_items.append((sl.cid, phi8, cp_now))
                ready_slots.append(sl)

        if ready_items:
            rls_pending.append((t, scale_t, bp_now.copy(), ready_items))

        # Record policy-independent candidate trace for timing increment & diagnostics (if t + HORIZON < T)
        if t + HORIZON < T:
            y_fut = enc.targets[t + HORIZON].astype(np.float64)
            e_b_fut = float(np.mean(np.square(bp_now - y_fut)))
            for sl in eligible_slots:
                cp_now = cand_preds_now[sl.cid]
                e_c_fut = float(np.mean(np.square(cp_now - y_fut)))
                frame_candidates[t].append({
                    "cid": sl.cid,
                    "n_evid": len(sl.paired_errors),
                    "y_gain": e_b_fut - e_c_fut,
                })

        # 7) Decisions for all policies at frame t
        # 7a) W10_plus_saved (exact §74 frozen gate)
        if not eligible_slots:
            ch_w10 = None
        else:
            best_in_cid = None
            best_in_err = float("inf")
            active_ok = False
            for sl in eligible_slots:
                if len(sl.paired_errors) < W10_CFG.min_evid:
                    continue
                arr = np.asarray(sl.paired_errors, dtype=np.float64)
                m_c = float(np.mean(arr[:, 0]))
                m_b = float(np.mean(arr[:, 1]))
                wf = float(np.mean(arr[:, 0] < arr[:, 1]))
                if sl.cid == w10_active_cid and m_c <= W10_CFG.ratio_stay * m_b:
                    active_ok = True
                if m_c <= W10_CFG.ratio_in * m_b and wf >= W10_CFG.min_win_frac:
                    if m_c < best_in_err:
                        best_in_err = m_c
                        best_in_cid = sl.cid
            if best_in_cid is not None:
                ch_w10 = best_in_cid
            elif active_ok and w10_active_cid in cand_preds_now:
                ch_w10 = w10_active_cid
            else:
                ch_w10 = None
        w10_active_cid = ch_w10

        # 7b) OnlineRLS_Continue
        ch_cont = None
        if ready_items:
            best_sc = 0.0
            for cid, phi8, _ in ready_items:
                sc = rls_cont.score(phi8)
                if sc > best_sc:
                    best_sc = sc
                    ch_cont = cid

        # 7c) OnlineRLS_Frozen30s (strictly identical to Continue before fork_frame!)
        if t < fork_frame or rls_froz is None:
            ch_froz = ch_cont
        else:
            ch_froz = None
            if ready_items:
                best_sc = 0.0
                for cid, phi8, _ in ready_items:
                    sc = rls_froz.score(phi8)
                    if sc > best_sc:
                        best_sc = sc
                        ch_froz = cid

        # 7d) OnlineConst_Continue (pure intercept-only: zero gain-feature peek on tie -> pick latest eligible ready slot!)
        ch_const = None
        if ready_items and rls_const.score(np.asarray([1.0])) > 0.0:
            ch_const = ready_items[-1][0]

        choices_t: dict[str, str | None] = {
            "W10_plus_saved": ch_w10,
            "OnlineRLS_Continue": ch_cont,
            "OnlineRLS_Frozen30s": ch_froz,
            "OnlineConst_Continue": ch_const,
        }

        # 7e) Frozen §76 Lin15_Neutral_tau0
        if lin15_frozen_model is not None:
            ch_lin = None
            if ready_slots:
                phis14 = np.asarray(
                    [compute_causal_features(sl, cand_preds_now[sl.cid], bp_now, base_mode_now) for sl in ready_slots],
                    dtype=np.float32,
                )
                scores14 = predict_selector(lin15_frozen_model, phis14)
                best_j = int(np.argmax(scores14))
                if float(scores14[best_j]) > 0.0:
                    ch_lin = ready_slots[best_j].cid
            choices_t["Lin15_Neutral_frozen"] = ch_lin

        for pk, ch in choices_t.items():
            if t > cutoff and ch != prev_cid[pk]:
                switches[pk] += 1
            prev_cid[pk] = ch
            chosen_cids[pk][t] = ch
            out_preds[pk][t] = base_pred[t] if ch is None else cand_preds_now[ch].astype(np.float32)

    return {
        "base_pred": base_pred,
        "out_preds": out_preds,
        "chosen_cids": chosen_cids,
        "switches": switches,
        "frame_candidates": frame_candidates,
        "updates_pre_fork": updates_pre_fork,
        "updates_post_fork": updates_post_fork,
        "cand_updates_post_fork": cand_updates_post_fork,
        "theta_at_fork": theta_at_fork if theta_at_fork is not None else np.zeros(RLS_DIM),
        "theta_final": rls_cont.theta.copy(),
        "theta_at_cut1000": theta_at_cut1000 if theta_at_cut1000 is not None else np.zeros(RLS_DIM),
        "const_theta_final": float(rls_const.theta[0]),
        "settled_training_log": settled_training_log,
    }


def run_s77_unit_tests(chain: Stage6M2Chain, dev_stream_a: np.ndarray, dev_stream_b: np.ndarray) -> dict:
    """All 6 §77.2 #2 & §77.3 #2 unit tests."""
    enc_a = chain.encode_wave(dev_stream_a)
    enc_b = chain.encode_wave(dev_stream_b)

    # 1) Exact parity between run_online_rls_rollout's W10_plus_saved and §74 run_pool_rollout
    r_ref = run_pool_rollout(chain, enc_a, W10_CFG, include_live_saved=True, mode="all_snaps")
    r_a = run_online_rls_rollout(chain, enc_a)
    w10_diff = float(np.max(np.abs(r_ref["out_pred"] - r_a["out_preds"]["W10_plus_saved"])))
    assert w10_diff == 0.0 and r_ref["chosen_cid"] == r_a["chosen_cids"]["W10_plus_saved"]

    # 2) Online RLS exact equivalence to batch Ridge regression on exact same settled prefix!
    log = r_a["settled_training_log"]
    assert len(log) > 20, "Expected settled training samples on dev_stream_a"
    A_batch = np.eye(RLS_DIM, dtype=np.float64) * L2_REG
    b_batch = np.zeros((RLS_DIM,), dtype=np.float64)
    for _, w, phi, y in log:
        A_batch += w * np.outer(phi, phi)
        b_batch += w * y * phi
    theta_batch = np.linalg.solve(A_batch, b_batch)
    rls_vs_batch_diff = float(np.max(np.abs(r_a["theta_final"] - theta_batch)))
    assert rls_vs_batch_diff < 1e-11, f"RLS vs batch Ridge diff={rls_vs_batch_diff}"

    # 3) Pre-fork (t < FORK_FRAME) bit-for-bit equality between Continue and Frozen30s
    pre_fork_diff = float(np.max(np.abs(
        r_a["out_preds"]["OnlineRLS_Continue"][:FORK_FRAME] - r_a["out_preds"]["OnlineRLS_Frozen30s"][:FORK_FRAME]
    )))
    pre_fork_ch_eq = (
        r_a["chosen_cids"]["OnlineRLS_Continue"][:FORK_FRAME] == r_a["chosen_cids"]["OnlineRLS_Frozen30s"][:FORK_FRAME]
    )
    assert pre_fork_diff == 0.0 and pre_fork_ch_eq

    # 4) Candidate-order invariance inside same-origin batch!
    r_rev = run_online_rls_rollout(chain, enc_a, reverse_cand_order_in_update=True)
    order_inv_theta_diff = float(np.max(np.abs(r_a["theta_final"] - r_rev["theta_final"])))
    order_inv_out_diff = float(np.max(np.abs(r_a["out_preds"]["OnlineRLS_Continue"] - r_rev["out_preds"]["OnlineRLS_Continue"])))
    assert order_inv_theta_diff < 1e-12 and order_inv_out_diff == 0.0

    # 5) Future audio perturbation strictly after t_cut=1000 does NOT change <= t_cut outputs, choices, OR RLS weights!
    t_cut = 1000
    rng = np.random.default_rng(20261215)
    w_pert = dev_stream_a.copy()
    cut_s = (t_cut + 1) * HOP
    w_pert[cut_s:] = -0.3 * w_pert[cut_s:] + 0.05 * rng.standard_normal(len(w_pert) - cut_s).astype(np.float32)
    r_pert = run_online_rls_rollout(chain, chain.encode_wave(w_pert))
    fut_pre_out_diff = float(np.max(np.abs(r_a["out_preds"]["OnlineRLS_Continue"][:t_cut + 1] - r_pert["out_preds"]["OnlineRLS_Continue"][:t_cut + 1])))
    fut_pre_ch_eq = (r_a["chosen_cids"]["OnlineRLS_Continue"][:t_cut + 1] == r_pert["chosen_cids"]["OnlineRLS_Continue"][:t_cut + 1])
    fut_pre_theta_diff = float(np.max(np.abs(r_a["theta_at_cut1000"] - r_pert["theta_at_cut1000"])))
    fut_post_diff = float(np.max(np.abs(r_a["out_preds"]["OnlineRLS_Continue"][t_cut + 5:] - r_pert["out_preds"]["OnlineRLS_Continue"][t_cut + 5:])))
    assert fut_pre_out_diff == 0.0 and fut_pre_ch_eq and fut_pre_theta_diff == 0.0 and fut_post_diff > 1e-3

    # 6) Cross-stream clean reset: running stream B after stream A produces 0.0 diff vs running stream B fresh
    r_b1 = run_online_rls_rollout(chain, enc_b)
    r_b2 = run_online_rls_rollout(chain, enc_b)
    cross_reset_diff = float(np.max(np.abs(r_b1["out_preds"]["OnlineRLS_Continue"] - r_b2["out_preds"]["OnlineRLS_Continue"])))
    assert cross_reset_diff == 0.0 and float(np.max(np.abs(r_b1["theta_final"] - r_b2["theta_final"]))) == 0.0

    # 7) §77.3 #2 Production-path `run_pool_rollout` dedup unit test (injecting duplicate snapshot directly in run_pool_rollout!)
    r_prod_clean = run_pool_rollout(chain, enc_a, W10_CFG, include_live_saved=True, mode="all_snaps", record_learning_trace=True, test_inject_dup_first_snap=False)
    r_prod_dup = run_pool_rollout(chain, enc_a, W10_CFG, include_live_saved=True, mode="all_snaps", record_learning_trace=True, test_inject_dup_first_snap=True)
    prod_dup_hits = int(r_prod_dup["dedup_skipped_count"])
    prod_out_diff = float(np.max(np.abs(r_prod_clean["out_pred"] - r_prod_dup["out_pred"])))
    prod_ch_eq = (r_prod_clean["chosen_cid"] == r_prod_dup["chosen_cid"])
    prod_cands_eq = all(
        [x["cid"] for x in r_prod_clean["frame_candidates"][t]] == [x["cid"] for x in r_prod_dup["frame_candidates"][t]]
        for t in range(len(enc_a.targets))
    )
    assert prod_dup_hits > 0 and prod_out_diff == 0.0 and prod_ch_eq and prod_cands_eq

    return {
        "pass": True,
        "w10_pool_parity_diff": w10_diff,
        "rls_vs_batch_ridge_max_diff": float(f"{rls_vs_batch_diff:.3e}"),
        "pre_fork_30s_max_diff": pre_fork_diff,
        "pre_fork_30s_choice_identical": pre_fork_ch_eq,
        "cand_order_invariance_theta_diff": float(f"{order_inv_theta_diff:.3e}"),
        "cand_order_invariance_out_diff": order_inv_out_diff,
        "future_pert_t1000_pre_out_diff": fut_pre_out_diff,
        "future_pert_t1000_pre_theta_diff": fut_pre_theta_diff,
        "future_pert_t1000_pre_choice_identical": fut_pre_ch_eq,
        "future_pert_t1000_post_out_diff": round(fut_post_diff, 5),
        "cross_stream_reset_diff": cross_reset_diff,
        "prod_run_pool_rollout_dedup_hits": prod_dup_hits,
        "prod_run_pool_rollout_dedup_out_diff": prod_out_diff,
        "prod_run_pool_rollout_dedup_cands_identical": prod_cands_eq,
    }


def disagreement_decomposition(
    base_pred: np.ndarray,
    out_w10: np.ndarray,
    ch_w10: list[str | None],
    out_onl: np.ndarray,
    ch_onl: list[str | None],
    targets: np.ndarray,
    sl: slice,
) -> dict[str, Any]:
    """§77.2 #4: Split every disagreement frame between OnlineRLS and W10+saved into 3 disjoint buckets."""
    t0, t1 = sl.start, sl.stop
    y_fut = targets[t0 + HORIZON:t1 + HORIZON].astype(np.float64)
    mb = np.mean(np.square(base_pred[t0:t1].astype(np.float64) - y_fut), axis=1)
    mw = np.mean(np.square(out_w10[t0:t1].astype(np.float64) - y_fut), axis=1)
    mo = np.mean(np.square(out_onl[t0:t1].astype(np.float64) - y_fut), axis=1)
    # Net increment of Online minus W10 on each frame: (mb - mo) - (mb - mw) = mw - mo (positive = Online better!)
    delta = mw - mo

    buckets = {
        "only_W10_invoked": {"frames": 0, "net_delta_onl_minus_w10": 0.0, "w10_gain_sum": 0.0},
        "only_Online_invoked": {"frames": 0, "net_delta_onl_minus_w10": 0.0, "onl_gain_sum": 0.0},
        "both_diff_cand": {"frames": 0, "net_delta_onl_minus_w10": 0.0},
    }
    agree_frames = 0
    for i, t in enumerate(range(t0, t1)):
        cw = ch_w10[t]
        co = ch_onl[t]
        if cw == co:
            agree_frames += 1
        elif cw is not None and co is None:
            buckets["only_W10_invoked"]["frames"] += 1
            buckets["only_W10_invoked"]["net_delta_onl_minus_w10"] += float(delta[i])
            buckets["only_W10_invoked"]["w10_gain_sum"] += float(mb[i] - mw[i])
        elif cw is None and co is not None:
            buckets["only_Online_invoked"]["frames"] += 1
            buckets["only_Online_invoked"]["net_delta_onl_minus_w10"] += float(delta[i])
            buckets["only_Online_invoked"]["onl_gain_sum"] += float(mb[i] - mo[i])
        else:
            buckets["both_diff_cand"]["frames"] += 1
            buckets["both_diff_cand"]["net_delta_onl_minus_w10"] += float(delta[i])

    for b in buckets.values():
        for k in list(b.keys()):
            if isinstance(b[k], float):
                b[k] = round(b[k], 5)
    return {
        "n_frames": t1 - t0,
        "agree_frames": agree_frames,
        "disagree_frames": (t1 - t0) - agree_frames,
        "buckets": buckets,
    }


def load_frozen_lin15_neutral(direction_key: str) -> dict:
    """Load exact frozen §76 Lin15_Neutral_tau0 weights from s75_frozen_selectors.npz."""
    z = np.load(str(FROZEN_NPZ_PATH))
    prefix = f"{direction_key}__Lin15_Neutral_tau0"
    return {
        "type": "linear",
        "mean": z[f"{prefix}__mean"],
        "std": z[f"{prefix}__std"],
        "beta": z[f"{prefix}__beta"],
    }


def main() -> None:
    t0 = time.perf_counter()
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

    # 1) All 7 unit tests (§77.2 #2 & §77.3 #2)
    wa_test, _ = join_crossfade([music_dev[3][1][:p_n], music_dev[0][1][5*SR:25*SR], music_dev[1][1][10*SR:25*SR], music_dev[0][1][50*SR:70*SR]], fade_n)
    wb_test, _ = join_crossfade([music_dev[4][1][:p_n], music_dev[1][1][5*SR:25*SR], music_dev[2][1][10*SR:25*SR], music_dev[1][1][50*SR:70*SR]], fade_n)
    unit_res = run_s77_unit_tests(chain, wa_test, wb_test)
    print(f"[UNIT 7/7 PASSED] {unit_res}", flush=True)

    lin15_for_music = load_frozen_lin15_neutral("env_to_music")
    lin15_for_demand = load_frozen_lin15_neutral("music_to_env")

    report: dict[str, Any] = {
        "audit_version": "s77_2_online_rls_and_30s_fork_v1",
        "code_sha256_prefix": {
            **code_digests(),
            "audit_saved_and_selector.py": hashlib.sha256((ROOT / "audit_saved_and_selector.py").read_bytes()).hexdigest()[:16],
            "audit_s77_online_rls.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
        "prelocked_rls_config": {
            "features": list(RLS_FEAT_NAMES),
            "scale_floor": SCALE_FLOOR,
            "scale_win": SCALE_WIN,
            "feat_clip": FEAT_CLIP,
            "target_clip": TARGET_CLIP,
            "l2_reg": L2_REG,
            "min_evid": MIN_EVID,
            "fork_sec": FORK_SEC,
            "fork_frame": FORK_FRAME,
            "forgetting_factor": 1.0,
            "hysteresis": False,
        },
        "unit_tests": unit_res,
        "domains": {},
    }

    policy_names = ["W10_plus_saved", "Lin15_Neutral_frozen", "OnlineConst_Continue", "OnlineRLS_Frozen30s", "OnlineRLS_Continue"]
    eval_windows = ("post_fork", "primary_0_2s", "full_target", "full_life")
    timing_windows = ("post_fork", "primary_0_2s", "full_target")

    for dom_name, pool, a1_off, a2_off, bc_off, lin_model in (
        ("music_dev_5", music_dev, 5 * SR, 50 * SR, 10 * SR, lin15_for_music),
        ("demand_10", demand_10, 10 * SR, 150 * SR, 10 * SR, lin15_for_demand),
    ):
        N = len(pool)
        per_pair = []

        for i in range(N):
            name_a, wav_a = pool[i]
            name_b, wav_b = pool[(i + 1) % N]
            name_c, wav_c = pool[(i + 2) % N]
            name_p, wav_p = pool[(i + 3) % N]

            ws, spans_s = join_crossfade([wav_p[:p_n], wav_a[a1_off:a1_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            wu, spans_u = join_crossfade([wav_p[:p_n], wav_c[bc_off:bc_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            enc_s = chain.encode_wave(ws)
            enc_u = chain.encode_wave(wu)

            cs_s = {k: to_clean_frame_span(spans_s[j]) for j, k in enumerate(("P", "A1", "B", "A2"))}
            a2_f = max(cs_s["A2"][0], FIRST_OUTPUT + HORIZON)
            ws_dict = build_window_slices(a2_f, len(enc_s.targets))
            t_end = len(enc_s.targets) - HORIZON
            ws_dict["post_fork"] = slice(FORK_FRAME, t_end)

            rs = run_online_rls_rollout(chain, enc_s, fork_frame=FORK_FRAME, lin15_frozen_model=lin_model)
            ru = run_online_rls_rollout(chain, enc_u, fork_frame=FORK_FRAME, lin15_frozen_model=lin_model)

            # Assert exact pre-fork parity on EVERY single stream!
            assert np.array_equal(rs["out_preds"]["OnlineRLS_Continue"][:FORK_FRAME], rs["out_preds"]["OnlineRLS_Frozen30s"][:FORK_FRAME])
            assert np.array_equal(ru["out_preds"]["OnlineRLS_Continue"][:FORK_FRAME], ru["out_preds"]["OnlineRLS_Frozen30s"][:FORK_FRAME])

            # Count post-fork decision divergence frames between Continue & Frozen30s
            div_s = sum(
                1 for t in range(FORK_FRAME, t_end)
                if rs["chosen_cids"]["OnlineRLS_Continue"][t] != rs["chosen_cids"]["OnlineRLS_Frozen30s"][t]
            )
            div_u = sum(
                1 for t in range(FORK_FRAME, t_end)
                if ru["chosen_cids"]["OnlineRLS_Continue"][t] != ru["chosen_cids"]["OnlineRLS_Frozen30s"][t]
            )

            pol_metrics = {}
            for pk in policy_names:
                w_s = eval_policy_windows(rs["base_pred"], rs["out_preds"][pk], rs["chosen_cids"][pk], enc_s.targets, {k: ws_dict[k] for k in eval_windows})
                w_u = eval_policy_windows(ru["base_pred"], ru["out_preds"][pk], ru["chosen_cids"][pk], enc_u.targets, {k: ws_dict[k] for k in eval_windows})
                tim_s = {wn: compute_timing_increment(rs["frame_candidates"], rs["chosen_cids"][pk], ws_dict[wn], min_evid=MIN_EVID) for wn in timing_windows}
                tim_u = {wn: compute_timing_increment(ru["frame_candidates"], ru["chosen_cids"][pk], ws_dict[wn], min_evid=MIN_EVID) for wn in timing_windows}
                pol_metrics[pk] = {
                    "seen": w_s,
                    "unseen": w_u,
                    "timing_seen": tim_s,
                    "timing_unseen": tim_u,
                    "switches_seen": rs["switches"][pk],
                    "switches_unseen": ru["switches"][pk],
                }

            # Disagreement decomposition vs W10_plus_saved (post_fork and primary_0_2s, separately for seen & unseen)
            disagree = {}
            for wn in ("post_fork", "primary_0_2s", "full_target"):
                disagree[wn] = {
                    "seen": disagreement_decomposition(
                        rs["base_pred"], rs["out_preds"]["W10_plus_saved"], rs["chosen_cids"]["W10_plus_saved"],
                        rs["out_preds"]["OnlineRLS_Continue"], rs["chosen_cids"]["OnlineRLS_Continue"],
                        enc_s.targets, ws_dict[wn],
                    ),
                    "unseen": disagreement_decomposition(
                        ru["base_pred"], ru["out_preds"]["W10_plus_saved"], ru["chosen_cids"]["W10_plus_saved"],
                        ru["out_preds"]["OnlineRLS_Continue"], ru["chosen_cids"]["OnlineRLS_Continue"],
                        enc_u.targets, ws_dict[wn],
                    ),
                }

            per_pair.append({
                "source_A": name_a,
                "updates_seen": {"pre_fork": rs["updates_pre_fork"], "post_fork": rs["updates_post_fork"], "post_fork_cands": rs["cand_updates_post_fork"]},
                "updates_unseen": {"pre_fork": ru["updates_pre_fork"], "post_fork": ru["updates_post_fork"], "post_fork_cands": ru["cand_updates_post_fork"]},
                "post_fork_div_frames": {"seen": div_s, "unseen": div_u},
                "theta_seen_fork": [round(float(x), 5) for x in rs["theta_at_fork"]],
                "theta_seen_final": [round(float(x), 5) for x in rs["theta_final"]],
                "policies": pol_metrics,
                "disagree_vs_W10plus": disagree,
            })

        # Domain-level aggregation
        def wtl(vals: list[float], eps: float = 1e-9) -> str:
            return f"{sum(v > eps for v in vals)}/{sum(abs(v) <= eps for v in vals)}/{sum(v < -eps for v in vals)}"

        def lmo_mean(vals: list[float]) -> float:
            if len(vals) <= 1:
                return vals[0]
            mi = int(np.argmax(vals))
            return float(np.mean([v for idx, v in enumerate(vals) if idx != mi]))

        def lmo_sum(vals: list[float]) -> float:
            if len(vals) <= 1:
                return vals[0]
            mi = int(np.argmax(vals))
            return float(sum(v for idx, v in enumerate(vals) if idx != mi))

        pol_summary = {}
        for pk in policy_names:
            w_agg = {}
            for wn in eval_windows:
                gs = [p["policies"][pk]["seen"][wn]["gain"] for p in per_pair]
                gu = [p["policies"][pk]["unseen"][wn]["gain"] for p in per_pair]
                eq = [0.5 * (a + b) for a, b in zip(gs, gu)]  # equal-weighted seen + unseen!
                # Paired vs Frozen30s & vs OnlineConst & vs W10_plus_saved
                eq_froz = [0.5 * (p["policies"]["OnlineRLS_Frozen30s"]["seen"][wn]["gain"] + p["policies"]["OnlineRLS_Frozen30s"]["unseen"][wn]["gain"]) for p in per_pair]
                eq_const = [0.5 * (p["policies"]["OnlineConst_Continue"]["seen"][wn]["gain"] + p["policies"]["OnlineConst_Continue"]["unseen"][wn]["gain"]) for p in per_pair]
                eq_w10 = [0.5 * (p["policies"]["W10_plus_saved"]["seen"][wn]["gain"] + p["policies"]["W10_plus_saved"]["unseen"][wn]["gain"]) for p in per_pair]
                d_froz = [a - b for a, b in zip(eq, eq_froz)]
                d_const = [a - b for a, b in zip(eq, eq_const)]
                d_w10 = [a - b for a, b in zip(eq, eq_w10)]
                d_w10_s = [gs[idx] - per_pair[idx]["policies"]["W10_plus_saved"]["seen"][wn]["gain"] for idx in range(N)]

                w_agg[wn] = {
                    "G_seen": round(float(np.mean(gs)), 6),
                    "G_seen_wtl": wtl(gs),
                    "G_seen_lmo": round(lmo_mean(gs), 6),
                    "G_unseen": round(float(np.mean(gu)), 6),
                    "G_unseen_wtl": wtl(gu),
                    "G_eq_mean": round(float(np.mean(eq)), 6),
                    "G_eq_lmo": round(lmo_mean(eq), 6),
                    "delta_eq_vs_Frozen30s": round(float(np.mean(d_froz)), 6),
                    "delta_eq_vs_Frozen30s_wtl": wtl(d_froz),
                    "delta_eq_vs_Frozen30s_lmo": round(lmo_mean(d_froz), 6),
                    "delta_eq_vs_Const": round(float(np.mean(d_const)), 6),
                    "delta_eq_vs_Const_wtl": wtl(d_const),
                    "delta_eq_vs_W10plus": round(float(np.mean(d_w10)), 6),
                    "delta_seen_vs_W10plus": round(float(np.mean(d_w10_s)), 6),
                    "delta_seen_vs_W10plus_wtl": wtl(d_w10_s),
                    "invoked_seen": int(sum(p["policies"][pk]["seen"][wn]["invoked_frames"] for p in per_pair)),
                    "invoked_unseen": int(sum(p["policies"][pk]["unseen"][wn]["invoked_frames"] for p in per_pair)),
                    "pos_gain_seen": round(sum(p["policies"][pk]["seen"][wn]["pos_gain_sum"] for p in per_pair), 4),
                    "neg_loss_seen": round(sum(p["policies"][pk]["seen"][wn]["neg_loss_sum"] for p in per_pair), 4),
                    "pos_gain_unseen": round(sum(p["policies"][pk]["unseen"][wn]["pos_gain_sum"] for p in per_pair), 4),
                    "neg_loss_unseen": round(sum(p["policies"][pk]["unseen"][wn]["neg_loss_sum"] for p in per_pair), 4),
                }

            t_agg = {}
            for wn in timing_windows:
                for side in ("seen", "unseen"):
                    tkey = f"timing_{side}"
                    incs = [p["policies"][pk][tkey][wn]["timing_inc"] for p in per_pair]
                    cfs = [p["policies"][pk][tkey][wn]["comparable_frames"] for p in per_pair]
                    part = [incs[j] for j in range(N) if cfs[j] > 0]
                    t_agg[f"{wn}_{side}"] = {
                        "part_sources": len(part),
                        "comparable_frames": int(sum(cfs)),
                        "wtl": wtl(part),
                        "total_inc": round(float(sum(incs)), 5),
                        "lmo_total_inc": round(lmo_sum(incs), 5),
                    }

            pol_summary[pk] = {
                "windows": w_agg,
                "timing": t_agg,
                "mean_switches_seen": round(float(np.mean([p["policies"][pk]["switches_seen"] for p in per_pair])), 2),
                "mean_switches_unseen": round(float(np.mean([p["policies"][pk]["switches_unseen"] for p in per_pair])), 2),
            }

        # Aggregate disagreement vs W10+saved
        dis_agg = {}
        for wn in ("post_fork", "primary_0_2s", "full_target"):
            dis_agg[wn] = {}
            for side in ("seen", "unseen"):
                b_names = ("only_W10_invoked", "only_Online_invoked", "both_diff_cand")
                dis_agg[wn][side] = {
                    "total_frames": int(sum(p["disagree_vs_W10plus"][wn][side]["n_frames"] for p in per_pair)),
                    "disagree_frames": int(sum(p["disagree_vs_W10plus"][wn][side]["disagree_frames"] for p in per_pair)),
                    "buckets": {
                        bn: {
                            "frames": int(sum(p["disagree_vs_W10plus"][wn][side]["buckets"][bn]["frames"] for p in per_pair)),
                            "net_delta_onl_minus_w10": round(sum(p["disagree_vs_W10plus"][wn][side]["buckets"][bn]["net_delta_onl_minus_w10"] for p in per_pair), 4),
                        }
                        for bn in b_names
                    },
                }

        report["domains"][dom_name] = {
            "n_pairs": N,
            "fork_diagnostics": {
                "mean_updates_pre_fork_seen": round(float(np.mean([p["updates_seen"]["pre_fork"] for p in per_pair])), 1),
                "mean_updates_post_fork_seen": round(float(np.mean([p["updates_seen"]["post_fork"] for p in per_pair])), 1),
                "mean_updates_post_fork_unseen": round(float(np.mean([p["updates_unseen"]["post_fork"] for p in per_pair])), 1),
                "total_div_frames_seen": int(sum(p["post_fork_div_frames"]["seen"] for p in per_pair)),
                "total_div_frames_unseen": int(sum(p["post_fork_div_frames"]["unseen"] for p in per_pair)),
                "pairs_with_div_seen": int(sum(1 for p in per_pair if p["post_fork_div_frames"]["seen"] > 0)),
                "pairs_with_div_unseen": int(sum(1 for p in per_pair if p["post_fork_div_frames"]["unseen"] > 0)),
            },
            "mean_theta_final_seen": {
                RLS_FEAT_NAMES[k]: round(float(np.mean([p["theta_seen_final"][k] for p in per_pair])), 5)
                for k in range(RLS_DIM)
            },
            "summary": pol_summary,
            "disagree_vs_W10plus": dis_agg,
            "per_pair": per_pair,
        }

        print(f"\n=== {dom_name} (N={N}, fork@{FORK_SEC}s=f{FORK_FRAME}) | fork_diag={report['domains'][dom_name]['fork_diagnostics']} ===", flush=True)
        for pk in policy_names:
            pf = pol_summary[pk]["windows"]["post_fork"]
            p02 = pol_summary[pk]["windows"]["primary_0_2s"]
            ft = pol_summary[pk]["windows"]["full_target"]
            ts = pol_summary[pk]["timing"]["post_fork_seen"]
            tu = pol_summary[pk]["timing"]["post_fork_unseen"]
            print(
                f"  {pk:22s} | post_fork eq={pf['G_eq_mean']:+.5f} (vsFroz={pf['delta_eq_vs_Frozen30s']:+.5f} {pf['delta_eq_vs_Frozen30s_wtl']}, vsConst={pf['delta_eq_vs_Const']:+.5f}) "
                f"| p02 s/u={p02['G_seen']:+.5f}/{p02['G_unseen']:+.5f} | tgt s/u={ft['G_seen']:+.5f}/{ft['G_unseen']:+.5f} "
                f"| TIM(pf s/u)={ts['total_inc']:+.3f}({ts['wtl']}) / {tu['total_inc']:+.3f}({tu['wtl']})",
                flush=True,
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
