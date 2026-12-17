"""Section 90 Core Engine: Prior-Anchored Exponential Forgetting RLS (Per-40ms-Frame Clock).

Exact §90.2 recursion (leaving §88 `s88_longlife_core.py` completely untouched!):
    S_t = gamma * S_{t-1} + Delta_A_t
    q_t = gamma * q_{t-1} + Delta_q_t
    A_t = L2_REG * I + S_t
    b_t = L2_REG * theta_0 + q_t
    theta_t = solve(A_t, b_t)

Key invariants:
- Decays S and q ONCE per 40ms audio frame t (even when no batch settles at t -> Delta = 0).
- Multi-candidate batch settling at t (origin t - HORIZON) uses equal weight 1/M per candidate AFTER decay.
- Zero oracle boundaries, zero reset points, zero scene labels; underlying ProgressiveShadow & candidate evidence
  windows are 100% untouched.
- Separates stream base-trace extraction (run ONCE per stream!) from per-gamma exact RLS cache construction,
  so all 6 fixed gamma levels reuse the exact same causal feature/gain trace while freeing per-gamma cache
  arrays between levels to keep peak RAM low!
"""
from __future__ import annotations

from collections import deque
import time
from typing import Any

import numpy as np

from audit_s77_online_rls import (
    L2_REG,
    MIN_EVID,
    RLS_DIM,
    SCALE_FLOOR,
    SCALE_WIN,
    TARGET_CLIP,
    build_rls_phi8,
)
from audit_saved_and_selector import VersionedSlot
from features_v1 import InstrumentedShadow
from run_stage5c_streaming import FIT_STAGES
from s88_longlife_core import classify_stream_frames
from tsl_stream import FIRST_OUTPUT, HORIZON, Stage6M2Chain

GAMMA_GRID = (1.0, 0.9997, 0.999, 0.998, 0.995, 0.99)
I_L2 = np.eye(RLS_DIM, dtype=np.float64) * L2_REG


class AnchoredForgettingRLSState:
    """Exact §90.2 Prior-Anchored Exponential Forgetting RLS state."""

    def __init__(self, theta_0: np.ndarray, gamma: float = 1.0, l2_reg: float = L2_REG) -> None:
        self.dim = RLS_DIM
        self.gamma = float(gamma)
        self.l2_reg = float(l2_reg)
        self.th0 = np.asarray(theta_0, dtype=np.float64).copy()
        self.S = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.q = np.zeros((self.dim,), dtype=np.float64)
        self.theta = self.th0.copy()

    def step_frame(self, phis: list[np.ndarray], y_rels: list[float], *, zero_reward_q: bool = False) -> None:
        """Decay ONCE for this 40ms frame, then add settled batch (if any), then solve."""
        if self.gamma != 1.0:
            self.S *= self.gamma
            self.q *= self.gamma
        M = len(phis)
        if M > 0:
            w = 1.0 / float(M)
            for phi, y in zip(phis, y_rels):
                p = np.asarray(phi, dtype=np.float64)
                self.S += w * np.outer(p, p)
                if not zero_reward_q:
                    self.q += w * float(y) * p
        A = np.eye(self.dim, dtype=np.float64) * self.l2_reg + self.S
        b = self.l2_reg * self.th0 + self.q
        self.theta = np.linalg.solve(A, b)

    def score(self, phi: np.ndarray) -> float:
        return float(np.dot(self.theta, np.asarray(phi, dtype=np.float64)))


def run_exact_forgetting_rollout(
    chain: Stage6M2Chain,
    enc,
    theta_0: np.ndarray,
    *,
    gamma: float = 1.0,
    mode: str = "online",  # "online" | "static" | "zero_q"
) -> dict[str, Any]:
    """Direct frame-by-frame reference rollout with exact §90.2 prior-anchored exponential forgetting."""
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

    rls = AnchoredForgettingRLSState(theta_0, gamma=gamma, l2_reg=L2_REG)
    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

    online_update = mode in ("online", "zero_q")
    zero_reward_q = (mode == "zero_q")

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

        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        phis_b, yrels_b = [], []
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            if online_update:
                e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
                for _, phi8_old, cp_old_rls in batch_items:
                    e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                    y_rel = 0.0 if zero_reward_q else float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                    phis_b.append(phi8_old)
                    yrels_b.append(y_rel)
        if online_update:
            # Decay ONCE on every 40ms frame t (even when phis_b is empty!)
            rls.step_frame(phis_b, yrels_b, zero_reward_q=zero_reward_q)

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
                retired_saved_slots = [s for s in retired_saved_slots if len(s.inflight) > 0]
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
            for cid, phi8, _ in ready_items:
                sc = rls.score(phi8)
                if sc > best_sc:
                    best_sc = sc
                    ch = cid

        chosen_cid[t] = ch
        out_pred[t] = base_pred[t] if ch is None else cand_preds_now[ch].astype(np.float32)

    y_fut = enc.targets[cutoff + HORIZON : t_end + HORIZON].astype(np.float64)
    mse_base_f = np.mean(np.square(base_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)
    mse_out_f = np.mean(np.square(out_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)
    return {
        "mse_base_life": float(np.mean(mse_base_f)),
        "mse_out_life": float(np.mean(mse_out_f)),
        "mse_base_f": mse_base_f,
        "mse_out_f": mse_out_f,
        "ch_life": chosen_cid[cutoff:t_end],
        "n_snaps_end": len(snap_slots),
    }


def extract_gamma_agnostic_trace(
    chain: Stage6M2Chain,
    enc,
    stream_id: str,
    seg_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run Stage6M2Chain + ProgressiveShadow ONCE per stream, extracting all gamma-independent causal data:
    - per-frame settled deltas `(dA_t, dq_t)` (exact float64, identical across all gamma!)
    - per-ready-frame padded `phi_pad`, `gain_pad`, `mask_pad`, `cids_nested`
    - `mse_base_f`, `frame_tags`
    """
    t0 = time.perf_counter()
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
    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

    # Exact per-frame settled increments indexed by rel = t - cutoff in [0, n_life)
    dA_seq = np.zeros((n_life, RLS_DIM, RLS_DIM), dtype=np.float64)
    dq_seq = np.zeros((n_life, RLS_DIM), dtype=np.float64)
    has_settle = np.zeros(n_life, dtype=bool)

    frame_rel_indices: list[int] = []
    frame_offsets: list[int] = [0]
    phi_flat: list[np.ndarray] = []
    gain_flat: list[float] = []
    cid_flat: list[str] = []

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

        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            if t < t_end and len(batch_items) > 0:
                rel = t - cutoff
                w = 1.0 / float(len(batch_items))
                e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
                dA = np.zeros((RLS_DIM, RLS_DIM), dtype=np.float64)
                dq = np.zeros((RLS_DIM,), dtype=np.float64)
                for _, phi8_old, cp_old_rls in batch_items:
                    e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                    y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                    dA += w * np.outer(phi8_old, phi8_old)
                    dq += w * y_rel * phi8_old
                dA_seq[rel] = dA
                dq_seq[rel] = dq
                has_settle[rel] = True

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
                retired_saved_slots = [s for s in retired_saved_slots if len(s.inflight) > 0]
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

        if t < t_end and ready_items:
            y_fut_t = enc.targets[t + HORIZON].astype(np.float64)
            bp_f32 = bp_now.astype(np.float32).astype(np.float64)
            eb_fut = float(np.mean(np.square(bp_f32 - y_fut_t)))
            frame_rel_indices.append(t - cutoff)
            for cid, phi8, cp_now in ready_items:
                cp_f32 = cp_now.astype(np.float32).astype(np.float64)
                ec_fut = float(np.mean(np.square(cp_f32 - y_fut_t)))
                phi_flat.append(phi8)
                gain_flat.append(eb_fut - ec_fut)
                cid_flat.append(cid)
            frame_offsets.append(len(phi_flat))

    y_fut = enc.targets[cutoff + HORIZON : t_end + HORIZON].astype(np.float64)
    mse_base_f = np.mean(np.square(base_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)

    n_rf = len(frame_rel_indices)
    max_m = max((frame_offsets[i + 1] - frame_offsets[i] for i in range(n_rf)), default=0)
    phi_pad = np.zeros((n_rf, max_m, RLS_DIM), dtype=np.float64)
    gain_pad = np.zeros((n_rf, max_m), dtype=np.float64)
    mask_pad = np.zeros((n_rf, max_m), dtype=bool)
    cids_nested: list[list[str]] = []
    for i in range(n_rf):
        lo, hi = frame_offsets[i], frame_offsets[i + 1]
        m = hi - lo
        phi_pad[i, :m] = phi_flat[lo:hi]
        gain_pad[i, :m] = gain_flat[lo:hi]
        mask_pad[i, :m] = True
        cids_nested.append(cid_flat[lo:hi])

    return {
        "stream_id": stream_id,
        "cutoff": cutoff,
        "t_end": t_end,
        "n_life": n_life,
        "mse_base_life": float(np.mean(mse_base_f)),
        "mse_base_f": mse_base_f,
        "n_ready_frames": n_rf,
        "frame_rel_indices": np.asarray(frame_rel_indices, dtype=np.int32),
        "phi_pad": phi_pad,
        "gain_pad": gain_pad,
        "mask_pad": mask_pad,
        "cids_nested": cids_nested,
        "dA_seq": dA_seq,
        "dq_seq": dq_seq,
        "has_settle": has_settle,
        "n_snaps_end": len(snap_slots),
        "extract_sec": round(time.perf_counter() - t0, 2),
        "frame_tags": classify_stream_frames(seg_meta, T),
    }


def build_gamma_cache_from_trace(trace: dict[str, Any], gamma: float) -> dict[str, Any]:
    """Compute exact (c0_pad, v_pad) for ONE fixed gamma from the gamma-agnostic base trace in ~0.1s!
    Also tracks mean ||S_t||_F and ||q_t||_2 diagnostics for §90.3 prior-dominance check!
    """
    n_life = trace["n_life"]
    n_rf = trace["n_ready_frames"]
    max_m = trace["phi_pad"].shape[1]
    dA_seq = trace["dA_seq"]
    dq_seq = trace["dq_seq"]
    has_settle = trace["has_settle"]
    fidx = trace["frame_rel_indices"]
    phi_pad = trace["phi_pad"]
    mask_pad = trace["mask_pad"]

    c0_pad = np.zeros((n_rf, max_m), dtype=np.float64)
    v_pad = np.zeros((n_rf, max_m, RLS_DIM), dtype=np.float64)

    S = np.zeros((RLS_DIM, RLS_DIM), dtype=np.float64)
    q = np.zeros((RLS_DIM,), dtype=np.float64)

    # Map ready frame rel -> row_i
    rf_ptr = 0
    s_norms: list[float] = []
    q_norms: list[float] = []
    prior_weight_fracs: list[float] = []  # tr(10I) / tr(10I + S_t)

    # Track cached inverse only valid for gamma == 1.0 when no settlement occurred
    A_inv = np.eye(RLS_DIM, dtype=np.float64) / L2_REG
    th_zero = np.zeros((RLS_DIM,), dtype=np.float64)
    dirty = False

    for rel in range(n_life):
        if gamma != 1.0:
            S *= gamma
            q *= gamma
            dirty = True
        if has_settle[rel]:
            S += dA_seq[rel]
            q += dq_seq[rel]
            dirty = True

        if rf_ptr < n_rf and int(fidx[rf_ptr]) == rel:
            if dirty:
                A = I_L2 + S
                A_inv = np.linalg.inv(A)
                th_zero = A_inv @ q
                dirty = False
            m_row = mask_pad[rf_ptr]
            P = phi_pad[rf_ptr, m_row]  # (m, 8)
            c0_pad[rf_ptr, m_row] = P @ th_zero
            # v = L2_REG * (A_inv @ phi) -> for batch P: L2_REG * (P @ A_inv.T)
            v_pad[rf_ptr, m_row] = L2_REG * (P @ A_inv.T)

            s_norms.append(float(np.linalg.norm(S, ord="fro")))
            q_norms.append(float(np.linalg.norm(q)))
            prior_weight_fracs.append(float(RLS_DIM * L2_REG / (RLS_DIM * L2_REG + np.trace(S))))
            rf_ptr += 1

    assert rf_ptr == n_rf
    return {
        "gamma": float(gamma),
        "c0_pad": c0_pad,
        "v_pad": v_pad,
        "mean_S_fro": float(np.mean(s_norms)) if s_norms else 0.0,
        "mean_q_l2": float(np.mean(q_norms)) if q_norms else 0.0,
        "mean_prior_trace_frac": float(np.mean(prior_weight_fracs)) if prior_weight_fracs else 1.0,
    }


def replay_with_gamma_cache(
    trace: dict[str, Any],
    gcache: dict[str, Any],
    theta_0: np.ndarray,
    *,
    mode: str = "online",  # "online" | "static" | "zero_q"
    need_details: bool = False,
) -> tuple[float, np.ndarray | None, list[str | None] | None]:
    n_rf = trace["n_ready_frames"]
    n_life = trace["n_life"]
    if n_rf == 0:
        if not need_details:
            return trace["mse_base_life"], None, None
        return trace["mse_base_life"], trace["mse_base_f"].copy(), [None] * n_life

    th = np.asarray(theta_0, dtype=np.float64)
    if mode == "online":
        scores = gcache["c0_pad"] + np.tensordot(gcache["v_pad"], th, axes=([2], [0]))
    elif mode == "static":
        scores = np.tensordot(trace["phi_pad"], th, axes=([2], [0]))
    elif mode == "zero_q":
        scores = np.tensordot(gcache["v_pad"], th, axes=([2], [0]))
    else:
        raise ValueError(mode)

    scores = np.where(trace["mask_pad"], scores, -np.inf)
    best_idx = np.argmax(scores, axis=1)
    best_sc = scores[np.arange(n_rf), best_idx]
    picked = best_sc > 0.0
    chosen_gains = np.where(picked, trace["gain_pad"][np.arange(n_rf), best_idx], 0.0)
    mse_life = trace["mse_base_life"] - float(np.sum(chosen_gains)) / float(n_life)

    if not need_details:
        return mse_life, None, None

    mse_out_f = trace["mse_base_f"].copy()
    fidx = trace["frame_rel_indices"]
    mse_out_f[fidx] -= chosen_gains

    ch_life: list[str | None] = [None] * n_life
    cids_nested = trace["cids_nested"]
    for i in range(n_rf):
        if picked[i]:
            ch_life[int(fidx[i])] = cids_nested[i][int(best_idx[i])]
    return mse_life, mse_out_f, ch_life
