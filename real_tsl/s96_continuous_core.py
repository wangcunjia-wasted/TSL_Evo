"""Section 96 Continuous Real-Recording Core Engine & §96.3 Diagnostics (Zero Artificial Splicing).

Leaves §88 (`s88_longlife_core.py`) and §90 (`s90_forgetting_core.py`) completely untouched.
Implements ALL §96.1 #3-#5 and §96.3 requirements:
- Exact §96.1 #3 pre-scoring mechanical QC on 16 kHz mono [-1, 1] waveforms.
- Clean single-segment continuous trace extraction (`extract_continuous_trace`) with ZERO 97s/193s
  artificial segment tags or resets, handling arbitrary durations and non-integer-frame tails cleanly.
- Independent birth for primary window [30.0s, 271.0s) = samples [480_000 : 4_336_000] vs full length
  [0, full_len) — primary window NEVER hears the first 30 seconds!
- Exact §96.3 opportunity, oracle upper bound U, realized gain G, mutually exclusive non-negative
  regret decomposition (missed_U + wrong_call_loss + subopt_call_loss == U - G), 3-class candidate
  coverage, and exact 4-quartile emitted-frame partition (1486 / 1500 / 1500 / 1520 = 6006 frames).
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
from s90_forgetting_core import build_gamma_cache_from_trace, replay_with_gamma_cache
from tsl_stream import FIRST_OUTPUT, HORIZON, SR, Stage6M2Chain

PRIMARY_OFFSET_SEC = 30.0
PRIMARY_DUR_SEC = 241.0
PRIMARY_START_SAMP = int(round(PRIMARY_OFFSET_SEC * SR))       # 480_000
PRIMARY_LEN_SAMP = int(round(PRIMARY_DUR_SEC * SR))            # 3_856_000
PRIMARY_END_SAMP = PRIMARY_START_SAMP + PRIMARY_LEN_SAMP       # 4_336_000
MIN_FULL_DUR_SEC = 300.0
MAX_FULL_DUR_SEC = 600.0
CLIP_THRESH = 32767.0 / 32768.0
FRAME_HOP = 640
MAX_ZERO_RUN_SAMP = 80_000
MIN_RMS_PRIMARY = 1e-4
MAX_CLIP_RATIO = 0.05

# Exact §96.1 #4 emitted-frame boundaries for 241.0s primary window (cutoff=14, t_end=6020):
# t in [14,1500) -> 1486; [1500,3000) -> 1500; [3000,4500) -> 1500; [4500,6020) -> 1520
QUARTILE_BOUNDS_T = (
    ("Q1_0_60s", 14, 1500),
    ("Q2_60_120s", 1500, 3000),
    ("Q3_120_180s", 3000, 4500),
    ("Q4_180_241s", 4500, 6020),
)


def max_consecutive_zeros(arr: np.ndarray) -> int:
    """Exact longest contiguous run of exact-zero samples."""
    is_zero = (arr == 0.0)
    if not np.any(is_zero):
        return 0
    padded = np.empty(len(is_zero) + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = is_zero.view(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return int(np.max(ends - starts)) if len(starts) > 0 else 0


def run_mechanical_qc(wave_16k_mono: np.ndarray) -> dict[str, Any]:
    """Exact §96.1 #3 pre-scoring mechanical QC on [-1, 1] 16 kHz mono waveform."""
    n = int(len(wave_16k_mono))
    dur_sec = float(n) / float(SR)
    if n < PRIMARY_END_SAMP or dur_sec < MIN_FULL_DUR_SEC or dur_sec > MAX_FULL_DUR_SEC:
        return {
            "pass": False,
            "reason": f"duration_out_of_range ({dur_sec:.2f}s not in [300, 600])",
            "n_samples": n,
            "duration_sec": dur_sec,
            "rms_primary": None,
            "max_zero_run_samples": None,
            "clip_frame_ratio": None,
        }

    w_p = np.asarray(wave_16k_mono[PRIMARY_START_SAMP:PRIMARY_END_SAMP], dtype=np.float64)
    assert len(w_p) == PRIMARY_LEN_SAMP
    rms_p = float(np.sqrt(np.mean(np.square(w_p))))
    zero_run = max_consecutive_zeros(w_p)
    n_frames = len(w_p) // FRAME_HOP
    frames = w_p[: n_frames * FRAME_HOP].reshape(n_frames, FRAME_HOP)
    clipped_frames = int(np.sum(np.max(np.abs(frames), axis=1) >= CLIP_THRESH))
    clip_ratio = float(clipped_frames) / float(n_frames)

    reasons = []
    if rms_p <= MIN_RMS_PRIMARY:
        reasons.append(f"rms_primary={rms_p:.3e}<=1e-4")
    if zero_run > MAX_ZERO_RUN_SAMP:
        reasons.append(f"max_zero_run={zero_run}>80000")
    if clip_ratio >= MAX_CLIP_RATIO:
        reasons.append(f"clip_ratio={clip_ratio:.4f}>=0.05")

    return {
        "pass": len(reasons) == 0,
        "reason": "ok" if not reasons else "; ".join(reasons),
        "n_samples": n,
        "duration_sec": dur_sec,
        "rms_primary": rms_p,
        "max_zero_run_samples": zero_run,
        "clipped_frames": clipped_frames,
        "total_qc_frames": n_frames,
        "clip_frame_ratio": clip_ratio,
    }


def slice_primary_window(wave_16k_mono: np.ndarray) -> np.ndarray:
    """Exact half-open [30.0s, 271.0s) slice = 3,856,000 samples (independent birth, never hears [0, 30s))."""
    assert len(wave_16k_mono) >= PRIMARY_END_SAMP, f"Wave too short ({len(wave_16k_mono)}) for [30, 271)s!"
    return np.asarray(wave_16k_mono[PRIMARY_START_SAMP:PRIMARY_END_SAMP], dtype=np.float32).copy()


def extract_continuous_trace(
    chain: Stage6M2Chain,
    enc,
    stream_id: str,
) -> dict[str, Any]:
    """Clean continuous-stream causal trace extraction (§96.1 #5 & §96.3).

    Identical causal shadow + RLS settlement math to `s90_forgetting_core.extract_gamma_agnostic_trace`,
    but with ZERO 97s/193s artificial segment tags or resets, plus exact §96.3 oracle/opportunity arrays.
    """
    t0 = time.perf_counter()
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON
    n_life = max(0, t_end - cutoff)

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

    dA_seq = np.zeros((n_life, RLS_DIM, RLS_DIM), dtype=np.float64)
    dq_seq = np.zeros((n_life, RLS_DIM), dtype=np.float64)
    has_settle = np.zeros(n_life, dtype=bool)

    frame_rel_indices: list[int] = []
    frame_offsets: list[int] = [0]
    phi_flat: list[np.ndarray] = []
    gain_flat: list[float] = []
    cid_flat: list[str] = []

    # Exact §96.3 per-frame opportunity & oracle upper bound arrays
    has_cand_f = np.zeros(n_life, dtype=bool)
    n_cands_f = np.zeros(n_life, dtype=np.int32)
    max_cand_gain_f = np.full(n_life, -np.inf, dtype=np.float64)
    U_f = np.zeros(n_life, dtype=np.float64)
    first_avail_frame: int | None = None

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
            rel = t - cutoff
            if first_avail_frame is None:
                first_avail_frame = t
            y_fut_t = enc.targets[t + HORIZON].astype(np.float64)
            bp_f32 = bp_now.astype(np.float32).astype(np.float64)
            eb_fut = float(np.mean(np.square(bp_f32 - y_fut_t)))
            frame_rel_indices.append(rel)
            best_g = -np.inf
            for cid, phi8, cp_now in ready_items:
                cp_f32 = cp_now.astype(np.float32).astype(np.float64)
                ec_fut = float(np.mean(np.square(cp_f32 - y_fut_t)))
                g = eb_fut - ec_fut
                if g > best_g:
                    best_g = g
                phi_flat.append(phi8)
                gain_flat.append(g)
                cid_flat.append(cid)
            frame_offsets.append(len(phi_flat))
            has_cand_f[rel] = True
            n_cands_f[rel] = len(ready_items)
            max_cand_gain_f[rel] = best_g
            U_f[rel] = max(0.0, best_g)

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
        "T": T,
        "cutoff": cutoff,
        "t_end": t_end,
        "n_life": n_life,
        "mse_base_life": float(np.mean(mse_base_f)) if n_life > 0 else 0.0,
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
        "has_cand_f": has_cand_f,
        "n_cands_f": n_cands_f,
        "max_cand_gain_f": max_cand_gain_f,
        "U_f": U_f,
        "first_avail_frame": first_avail_frame,
        "n_snaps_end": len(snap_slots),
        "n_writes_end": len(model.writes),
        "extract_sec": round(time.perf_counter() - t0, 2),
    }


def _summarize_window_slice(
    mse_base_f: np.ndarray,
    mse_out_f: np.ndarray,
    U_f: np.ndarray,
    has_cand_f: np.ndarray,
    n_cands_f: np.ndarray,
    max_cand_gain_f: np.ndarray,
    called_f: np.ndarray,
    ch_slice: list[str | None],
) -> dict[str, Any]:
    """Exact §96.3 opportunity, oracle U, realized G, and mutually exclusive non-negative regret split."""
    n = int(len(mse_out_f))
    err_base_sum = float(np.sum(mse_base_f))
    err_out_sum = float(np.sum(mse_out_f))
    G_f = mse_base_f - mse_out_f
    regret_f = U_f - G_f

    # Mutually exclusive partition of ALL n frames (§96.3):
    # 1) not called -> missed = U_f
    # 2) called & G < 0 -> wrong_call = U_f - G_f
    # 3) called & G >= 0 -> subopt_call = U_f - G_f
    m_missed = ~called_f
    m_wrong = called_f & (G_f < 0.0)
    m_subopt = called_f & (G_f >= 0.0)

    n_missed = int(np.sum(m_missed))
    n_wrong = int(np.sum(m_wrong))
    n_subopt = int(np.sum(m_subopt))
    assert n_missed + n_wrong + n_subopt == n

    l_missed_arr = U_f[m_missed]
    l_wrong_arr = regret_f[m_wrong]
    l_subopt_arr = regret_f[m_subopt]

    # Assert non-negativity (allowing tiny IEEE754 rounding <= 1e-13)
    if len(l_missed_arr) > 0:
        assert float(np.min(l_missed_arr)) >= -1e-13
    if len(l_wrong_arr) > 0:
        assert float(np.min(l_wrong_arr)) >= -1e-13
    if len(l_subopt_arr) > 0:
        assert float(np.min(l_subopt_arr)) >= -1e-13

    s_missed = float(np.sum(np.maximum(0.0, l_missed_arr)))
    s_wrong = float(np.sum(np.maximum(0.0, l_wrong_arr)))
    s_subopt = float(np.sum(np.maximum(0.0, l_subopt_arr)))
    U_sum = float(np.sum(U_f))
    G_sum = float(np.sum(G_f))
    reg_sum = float(np.sum(regret_f))
    assert abs((s_missed + s_wrong + s_subopt) - reg_sum) < 1e-10, f"Regret split mismatch: {s_missed+s_wrong+s_subopt} vs {reg_sum}"

    # 3-class opportunity split: no_cand / all_worse_than_base / has_better_than_base
    n_no_cand = int(np.sum(~has_cand_f))
    n_all_worse = int(np.sum(has_cand_f & (max_cand_gain_f <= 0.0)))
    n_has_better = int(np.sum(has_cand_f & (max_cand_gain_f > 0.0)))
    assert n_no_cand + n_all_worse + n_has_better == n

    n_has_cand = n - n_no_cand
    n_called = int(np.sum(called_f))
    switches = sum(1 for i in range(1, n) if ch_slice[i] != ch_slice[i - 1])

    return {
        "n_frames": n,
        "err_base_sum": err_base_sum,
        "err_out_sum": err_out_sum,
        "mse_base": err_base_sum / float(n) if n > 0 else 0.0,
        "mse_out": err_out_sum / float(n) if n > 0 else 0.0,
        "U_sum": U_sum,
        "G_sum": G_sum,
        "regret_sum": reg_sum,
        "U_mean": U_sum / float(n) if n > 0 else 0.0,
        "G_mean": G_sum / float(n) if n > 0 else 0.0,
        "regret_mean": reg_sum / float(n) if n > 0 else 0.0,
        "missed_n": n_missed,
        "missed_sum": s_missed,
        "wrong_n": n_wrong,
        "wrong_sum": s_wrong,
        "subopt_n": n_subopt,
        "subopt_sum": s_subopt,
        "has_cand_n": n_has_cand,
        "has_cand_frac": float(n_has_cand) / float(n) if n > 0 else 0.0,
        "no_cand_n": n_no_cand,
        "all_worse_n": n_all_worse,
        "has_better_n": n_has_better,
        "mean_n_cands_all": float(np.mean(n_cands_f)) if n > 0 else 0.0,
        "mean_n_cands_when_ready": (float(np.mean(n_cands_f[has_cand_f])) if n_has_cand > 0 else None),
        "call_n": n_called,
        "call_rate_all": float(n_called) / float(n) if n > 0 else 0.0,
        "call_rate_when_ready": (float(n_called) / float(n_has_cand) if n_has_cand > 0 else None),
        "switches": int(switches),
    }


def evaluate_continuous_arm(
    trace: dict[str, Any],
    gcache: dict[str, Any] | None,
    theta_0: np.ndarray,
    *,
    mode: str = "online",  # "online" | "static" | "zero_q" | "base"
    compute_quartiles: bool = False,
) -> tuple[dict[str, Any], list[str | None]]:
    """Evaluate one frozen arm on a continuous trace, returning exact §96.3 summary + ch_life."""
    n_life = trace["n_life"]
    if mode == "base":
        mse_out_f = trace["mse_base_f"].copy()
        ch_life: list[str | None] = [None] * n_life
    else:
        dummy_gc = {"c0_pad": None, "v_pad": None} if gcache is None else gcache
        _, mse_out_f, ch_life = replay_with_gamma_cache(trace, dummy_gc, theta_0, mode=mode, need_details=True)
        assert mse_out_f is not None and ch_life is not None

    called_f = np.fromiter((c is not None for c in ch_life), dtype=bool, count=n_life)
    summary = _summarize_window_slice(
        trace["mse_base_f"], mse_out_f, trace["U_f"],
        trace["has_cand_f"], trace["n_cands_f"], trace["max_cand_gain_f"],
        called_f, ch_life,
    )
    fa = trace["first_avail_frame"]
    summary["first_avail_frame"] = fa
    summary["first_avail_sec"] = (round(float(fa) * 0.04, 3) if fa is not None else None)
    summary["n_snaps_end"] = int(trace["n_snaps_end"])
    summary["n_writes_end"] = int(trace["n_writes_end"])

    if compute_quartiles:
        cutoff = int(trace["cutoff"])
        assert cutoff == 14 and n_life == 6006, f"Expected primary 241s (cutoff=14, n_life=6006), got ({cutoff}, {n_life})"
        qs = {}
        q_n_sum = 0
        q_err_sum = 0.0
        for qname, t_lo, t_hi in QUARTILE_BOUNDS_T:
            r_lo, r_hi = t_lo - cutoff, t_hi - cutoff
            qs[qname] = _summarize_window_slice(
                trace["mse_base_f"][r_lo:r_hi], mse_out_f[r_lo:r_hi], trace["U_f"][r_lo:r_hi],
                trace["has_cand_f"][r_lo:r_hi], trace["n_cands_f"][r_lo:r_hi], trace["max_cand_gain_f"][r_lo:r_hi],
                called_f[r_lo:r_hi], ch_life[r_lo:r_hi],
            )
            q_n_sum += qs[qname]["n_frames"]
            q_err_sum += qs[qname]["err_out_sum"]
        assert [qs[q]["n_frames"] for q, _, _ in QUARTILE_BOUNDS_T] == [1486, 1500, 1500, 1520]
        assert q_n_sum == 6006
        assert abs(q_err_sum - summary["err_out_sum"]) < 1e-10
        summary["quartiles"] = qs

    return summary, ch_life
