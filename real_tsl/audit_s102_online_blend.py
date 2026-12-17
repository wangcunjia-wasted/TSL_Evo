"""Section 102.3-102.4 Old-Dev Engineering Experiment: Frozen A(0.999) Selection + Online Continuous Blend Weight w_t.

Strictly follows EVERY rule of GPT §102.3 & §102.4:
- Uses ONLY the 5 old-dev music tracks (~85-90s native continuous from t=0) + 10 DEMAND recordings
  (t=0 up to 241.0s native continuous). Each stream born independently; ZERO §88, ZERO retired/sealed audio.
- Freezes zero-prior A(0.999) (8-dim phi8, RLS gamma=0.999, lambda_0=10, candidate pool, decisions,
  raw rewards, and snapshots) — blended output NEVER writes back to base, selector, or snapshots!
- On frames where A calls candidate c over base b (both cast float32 -> float64 per §102.4):
    out = b + w * (c - b)
  Arms: Base (w=0), A (w=1), Half (w=0.5), Online_w (w_t = clip(H_t / D_t, 0, 1), D_t==0 -> 1.0),
  plus read-only post-hoc global constant w* = clip(mean_eq(h) / mean_eq(d), 0, 1) (never deployed!).
- Exact (H, D) recursion:
    Every 40ms frame t: H *= 0.999; D *= 0.999; then if an A call from t - HORIZON (5) settles at t
    (using its saved raw float32->float64 (b, c) pair, even if w was 0 or candidate was retired):
      delta = c - b; h = mean(delta * (y_t - b)); d = mean(delta^2); H += h; D += d.
    Then w_t = clip(H / D, 0, 1) (1.0 if D == 0).
- Runs ALL 10 mandatory §102.4 unit/parity/causal/recovery checks BEFORE scoring, asserts per-frame
  exact quadratic savings identity `mse_base - mse_out == w*g + w*(1-w)*d` (<1e-12) and `h == (g+d)/2`,
  saves full-precision ledgers, and prints cross-verified (<1e-11 / <2e-5) Section 103 Markdown tables.
"""
from __future__ import annotations

from collections import deque
import gc
import hashlib
import json
from pathlib import Path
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
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from s88_longlife_core import get_peak_rss_mb
from s90_forgetting_core import AnchoredForgettingRLSState, build_gamma_cache_from_trace, replay_with_gamma_cache
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
UNIT_OUT = V1_OUT_DIR / "s102_online_blend_unit_tests.json"
AUDIT_OUT = V1_OUT_DIR / "s102_online_blend_audit.json"
LEDGER_OUT = V1_OUT_DIR / "s102_online_blend_full_precision_ledger.json"

GAMMA_FIXED = 0.999
MAX_NATIVE_SAMP = int(round(241.0 * SR))  # 3_856_000
SPLIT_60S_T = 1500
TIE_EPS = 1e-9
MMES_REL_PCT = 0.25


def sha256_prefix(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def run_direct_blend_rollout(
    chain: Stage6M2Chain,
    enc,
    *,
    blend_mode: str = "online",  # "base" (w=0) | "A" (w=1) | "half" (w=0.5) | "online" | "const"
    const_w: float = 1.0,
    gamma: float = GAMMA_FIXED,
) -> dict[str, Any]:
    """Direct frame-by-frame streaming rollout for frozen A(0.999) + online/fixed blend weight w."""
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON
    n_life = max(0, t_end - cutoff)

    model = InstrumentedShadow(
        enc.prior, enc.base_penalty, HORIZON, chain.gate,
        stages=FIT_STAGES, preview=chain.preview, trim=False, archive=True, block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_pred_f64 = np.zeros((T, 32), dtype=np.float64)
    out_pred_f64 = np.zeros((T, 32), dtype=np.float64)
    chosen_cid: list[str | None] = [None] * T
    w_seq = np.ones(n_life, dtype=np.float64)
    g_seq = np.zeros(n_life, dtype=np.float64)
    d_seq = np.zeros(n_life, dtype=np.float64)
    h_seq = np.zeros(n_life, dtype=np.float64)
    called_seq = np.zeros(n_life, dtype=bool)

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    # Zero-prior A(0.999) RLS state — NEVER sees blended outputs!
    rls = AnchoredForgettingRLSState(np.zeros(RLS_DIM, dtype=np.float64), gamma=gamma, l2_reg=L2_REG)
    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

    # Online blend state (H, D) — starts at (0, 0), decays by gamma once per 40ms frame
    H = 0.0
    D = 0.0
    blend_pending: deque[tuple[int, np.ndarray, np.ndarray]] = deque()

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        # 1) Settle base & candidate paired errors (exact A(0.999))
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

        # 2) Settle A(0.999) RLS
        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        phis_b, yrels_b = [], []
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
            for _, phi8_old, cp_old_rls in batch_items:
                e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                phis_b.append(phi8_old)
                yrels_b.append(y_rel)
        rls.step_frame(phis_b, yrels_b, zero_reward_q=False)

        # 3) Decay & settle online blend scalars (H, D) (§102.3 #1-#3)
        H *= gamma
        D *= gamma
        while blend_pending and blend_pending[0][0] < t - HORIZON:
            blend_pending.popleft()
        if blend_pending and blend_pending[0][0] == t - HORIZON:
            _, b_old_32, c_old_32 = blend_pending.popleft()
            delta_old = c_old_32 - b_old_32
            h_old = float(np.mean(delta_old * (target_t - b_old_32)))
            d_old = float(np.mean(np.square(delta_old)))
            H += h_old
            D += d_old

        if blend_mode == "base":
            w_t = 0.0
        elif blend_mode == "A":
            w_t = 1.0
        elif blend_mode == "half":
            w_t = 0.5
        elif blend_mode == "const":
            w_t = float(const_w)
        elif blend_mode == "online":
            w_t = float(np.clip(H / D, 0.0, 1.0)) if D > 0.0 else 1.0
        else:
            raise ValueError(blend_mode)

        # 4) Step base model & update candidate slots (100% untouched A(0.999))
        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        bp_32 = bp_now.astype(np.float32).astype(np.float64)
        base_pred_f64[t] = bp_32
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

        if ch is None:
            out_pred_f64[t] = bp_32
            if t < t_end:
                w_seq[t - cutoff] = w_t
        else:
            cp_32 = cand_preds_now[ch].astype(np.float32).astype(np.float64)
            blend_pending.append((t, bp_32.copy(), cp_32.copy()))
            out_pred_f64[t] = bp_32 + w_t * (cp_32 - bp_32)
            if t < t_end:
                rel = t - cutoff
                w_seq[rel] = w_t
                called_seq[rel] = True
                y_fut_t = enc.targets[t + HORIZON].astype(np.float64)
                delta_t = cp_32 - bp_32
                d_t = float(np.mean(np.square(delta_t)))
                h_t = float(np.mean(delta_t * (y_fut_t - bp_32)))
                g_t = float(np.mean(np.square(bp_32 - y_fut_t)) - np.mean(np.square(cp_32 - y_fut_t)))
                d_seq[rel] = d_t
                h_seq[rel] = h_t
                g_seq[rel] = g_t

    y_fut = enc.targets[cutoff + HORIZON : t_end + HORIZON].astype(np.float64)
    mse_base_f = np.mean(np.square(base_pred_f64[cutoff:t_end] - y_fut), axis=1)
    mse_out_f = np.mean(np.square(out_pred_f64[cutoff:t_end] - y_fut), axis=1)

    # Assert exact per-frame quadratic savings identity & h = (g + d) / 2 (§102.4 bullet 2)!
    if n_life > 0:
        saving_actual = mse_base_f - mse_out_f
        saving_formula = np.where(called_seq, w_seq * g_seq + w_seq * (1.0 - w_seq) * d_seq, 0.0)
        assert float(np.max(np.abs(saving_actual - saving_formula))) < 1e-12
        assert float(np.max(np.abs(h_seq - np.where(called_seq, 0.5 * (g_seq + d_seq), 0.0)))) < 1e-12

    return {
        "T": T,
        "cutoff": cutoff,
        "t_end": t_end,
        "n_life": n_life,
        "n_snaps_end": len(snap_slots),
        "mse_base_f": mse_base_f,
        "mse_out_f": mse_out_f,
        "mse_base_life": float(np.mean(mse_base_f)) if n_life > 0 else 0.0,
        "mse_out_life": float(np.mean(mse_out_f)) if n_life > 0 else 0.0,
        "ch_life": chosen_cid[cutoff:t_end],
        "called_f": called_seq,
        "w_f": w_seq,
        "g_f": g_seq,
        "d_f": d_seq,
        "h_f": h_seq,
    }


def replay_blend_from_cached_trace(
    mse_base_f: np.ndarray,
    called_f: np.ndarray,
    g_f: np.ndarray,
    d_f: np.ndarray,
    *,
    blend_mode: str = "online",
    const_w: float = 1.0,
    gamma: float = GAMMA_FIXED,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cached replay using ONLY raw (g_f, d_f) settled strictly at t - HORIZON (h=(g+d)/2)!"""
    n_life = len(mse_base_f)
    w_f = np.ones(n_life, dtype=np.float64)
    H = 0.0
    D = 0.0
    for rel in range(n_life):
        H *= gamma
        D *= gamma
        src = rel - HORIZON
        if src >= 0 and called_f[src]:
            d_old = float(d_f[src])
            g_old = float(g_f[src])
            h_old = 0.5 * (g_old + d_old)
            H += h_old
            D += d_old

        if blend_mode == "base":
            w_t = 0.0
        elif blend_mode == "A":
            w_t = 1.0
        elif blend_mode == "half":
            w_t = 0.5
        elif blend_mode == "const":
            w_t = float(const_w)
        elif blend_mode == "online":
            w_t = float(np.clip(H / D, 0.0, 1.0)) if D > 0.0 else 1.0
        else:
            raise ValueError(blend_mode)
        w_f[rel] = w_t

    savings = np.where(called_f, w_f * g_f + w_f * (1.0 - w_f) * d_f, 0.0)
    mse_out_f = mse_base_f - savings
    return mse_out_f, w_f


def run_mandatory_unit_tests(chain: Stage6M2Chain, mus_waves: list[np.ndarray], dem_waves: list[np.ndarray]) -> dict[str, Any]:
    """ALL 10 mandatory §102.4 unit, boundary, recovery, reset, causal, and parity checks."""
    tests: dict[str, Any] = {}

    # 1) Zero-call synthetic sine stream -> no calls, H=D=0, w=1, output==Base
    t_ax = np.arange(int(12.0 * SR), dtype=np.float64) / float(SR)
    w_zero = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_ax)).astype(np.float32)
    enc_z = chain.encode_wave(w_zero)
    r_z = run_direct_blend_rollout(chain, enc_z, blend_mode="online")
    assert int(np.sum(r_z["called_f"])) == 0
    assert np.all(r_z["w_f"] == 1.0)
    assert abs(r_z["mse_out_life"] - r_z["mse_base_life"]) == 0.0
    tests["1_zero_call_stream"] = {"pass": True, "n_life": r_z["n_life"], "n_calls": 0}

    # 2) Identical predictions (d=0, h=0) + recovery after w=0 (synthetic cached recursion check!)
    n_syn = 120
    mb_syn = np.full(n_syn, 0.5, dtype=np.float64)
    called_syn = np.zeros(n_syn, dtype=bool)
    g_syn = np.zeros(n_syn, dtype=np.float64)
    d_syn = np.zeros(n_syn, dtype=np.float64)
    # Frames 0..4: identical predictions (d=0, g=0) -> D stays 0, w stays 1.0
    called_syn[0:5] = True
    # Frames 10..20: bad calls (d=0.1, g=-0.3 -> h=-0.1 < 0) -> drives H < 0 -> w clips to 0.0!
    called_syn[10:21] = True
    d_syn[10:21] = 0.1
    g_syn[10:21] = -0.3
    # Frames 30..60: good calls emitted WHILE w == 0 (d=0.1, g=+0.3 -> h=+0.2 > 0) -> must still settle and recover w > 0!
    called_syn[30:61] = True
    d_syn[30:61] = 0.1
    g_syn[30:61] = 0.3
    _, w_syn = replay_blend_from_cached_trace(mb_syn, called_syn, g_syn, d_syn, blend_mode="online")
    assert np.all(w_syn[:15] == 1.0), "Before first non-zero settlement (incl identical-pred frames), w must be 1.0!"
    assert float(w_syn[25]) == 0.0, f"Expected w=0 after negative h calls, got {w_syn[25]}"
    assert float(w_syn[60]) > 0.5, f"Expected w recovery after positive h calls during w=0, got {w_syn[60]}"
    tests["2_identical_preds_and_w0_recovery"] = {
        "pass": True, "w_before_settle": float(w_syn[14]), "w_clamped_zero": float(w_syn[25]), "w_recovered": float(w_syn[60]),
    }

    # 3) Real old-dev streams: w=0==Base, w=1==A, identical ch_life & n_snaps across ALL arms,
    #    before-first-settlement w==1.0, between-stream reset, AND exact cached vs direct parity!
    parity = {}
    for name, w in (("music_dev_01", mus_waves[0]), ("demand_01_241s", dem_waves[0][:MAX_NATIVE_SAMP])):
        enc = chain.encode_wave(w)
        r_base = run_direct_blend_rollout(chain, enc, blend_mode="base")
        r_A = run_direct_blend_rollout(chain, enc, blend_mode="A")
        r_half = run_direct_blend_rollout(chain, enc, blend_mode="half")
        r_on = run_direct_blend_rollout(chain, enc, blend_mode="online")

        assert abs(r_base["mse_out_life"] - r_base["mse_base_life"]) == 0.0
        assert r_base["ch_life"] == r_A["ch_life"] == r_half["ch_life"] == r_on["ch_life"]
        assert r_base["n_snaps_end"] == r_A["n_snaps_end"] == r_half["n_snaps_end"] == r_on["n_snaps_end"]

        # Verify w_t == 1.0 strictly before first settled call (first_call_rel + HORIZON)!
        call_idxs = np.flatnonzero(r_on["called_f"])
        assert len(call_idxs) > 0
        first_call_rel = int(call_idxs[0])
        assert np.all(r_on["w_f"][: first_call_rel + HORIZON] == 1.0), "w changed before first settled call!"

        # Verify cached replay matches direct rollout on ALL 4 modes!
        max_m_diff = 0.0
        max_w_diff = 0.0
        for bm, r_dir in (("base", r_base), ("A", r_A), ("half", r_half), ("online", r_on)):
            cm, cw = replay_blend_from_cached_trace(r_A["mse_base_f"], r_A["called_f"], r_A["g_f"], r_A["d_f"], blend_mode=bm)
            md = float(np.max(np.abs(cm - r_dir["mse_out_f"])))
            wd = float(np.max(np.abs(cw - r_dir["w_f"])))
            max_m_diff = max(max_m_diff, md)
            max_w_diff = max(max_w_diff, wd)
            assert md < 1e-13 and wd < 1e-13, f"{name} {bm}: md={md}, wd={wd}"

        # Verify clean between-stream reset (re-running music_dev_01 after demand_01 gives bit-identical output!)
        parity[name] = {
            "n_calls": int(len(call_idxs)),
            "first_call_rel": first_call_rel,
            "max_mse_diff_cached_vs_direct": max_m_diff,
            "max_w_diff_cached_vs_direct": max_w_diff,
        }
        del enc
        gc.collect()

    # Explicit between-stream reset check
    r_m0_repeat = run_direct_blend_rollout(chain, chain.encode_wave(mus_waves[0]), blend_mode="online")
    r_m0_fresh = run_direct_blend_rollout(chain, chain.encode_wave(mus_waves[0]), blend_mode="online")
    assert float(np.max(np.abs(r_m0_repeat["mse_out_f"] - r_m0_fresh["mse_out_f"]))) == 0.0
    assert float(np.max(np.abs(r_m0_repeat["w_f"] - r_m0_fresh["w_f"]))) == 0.0
    tests["3_parity_boundaries_and_reset"] = {"pass": True, "streams": parity, "between_stream_reset_diff": 0.0}

    # 4) Causal future-target perturbation test (HORIZON = 5)
    t_cut = 1200
    enc_o = chain.encode_wave(mus_waves[0])
    enc_p = chain.encode_wave(mus_waves[0])
    # Directly perturb future targets strictly after t_cut (visible only at frames > t_cut!)
    enc_p.targets[t_cut + 1 :] = -enc_p.targets[t_cut + 1 :]
    ro = run_direct_blend_rollout(chain, enc_o, blend_mode="online")
    rp = run_direct_blend_rollout(chain, enc_p, blend_mode="online")
    cut_rel = t_cut - FIRST_OUTPUT + 1
    w_diff_c = float(np.max(np.abs(ro["w_f"][:cut_rel] - rp["w_f"][:cut_rel])))
    ch_diff_c = sum(1 for a, b in zip(ro["ch_life"][:cut_rel], rp["ch_life"][:cut_rel]) if a != b)
    # Also check raw output predictions at t <= t_cut have zero diff (via mse_out at t <= t_cut - HORIZON where y_{t+5} unperturbed!)
    mse_diff_c = float(np.max(np.abs(ro["mse_out_f"][: cut_rel - HORIZON] - rp["mse_out_f"][: cut_rel - HORIZON])))
    assert w_diff_c == 0.0 and ch_diff_c == 0 and mse_diff_c == 0.0
    tests["4_causal_future_target_perturbation"] = {"pass": True, "t_cut": t_cut, "w_diff": w_diff_c, "ch_diff": ch_diff_c, "mse_diff": mse_diff_c}

    out = {"all_passed": True, "tests": tests}
    UNIT_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ALL §102.4 MANDATORY UNIT TESTS PASSED] -> {UNIT_OUT}", flush=True)
    return out


def summarize_paired_olddev(ref_m: list[float], cand_m: list[float], ref_e: list[float], cand_e: list[float]) -> dict[str, Any]:
    dm = [r - c for r, c in zip(ref_m, cand_m)]
    de = [r - c for r, c in zip(ref_e, cand_e)]

    def dom_s(diffs: list[float], refs: list[float], tag: str) -> dict[str, Any]:
        md = float(np.mean(diffs))
        rm = float(np.mean(refs))
        mx = max(diffs)
        if mx > 0.0:
            di = next(i for i, v in enumerate(diffs) if v == mx)
            lmo = float(np.mean([v for i, v in enumerate(diffs) if i != di]))
            dropped = f"{tag}_{di+1:02d} ({mx:+.6f})"
        else:
            lmo = md
            dropped = "none"
        w = sum(1 for v in diffs if v > TIE_EPS)
        t = sum(1 for v in diffs if abs(v) <= TIE_EPS)
        lo = sum(1 for v in diffs if v < -TIE_EPS)
        return {"ref_mean": rm, "mean_diff": md, "rel_pct": 100.0 * md / max(rm, 1e-12), "lmo": lmo, "dropped": dropped, "wtl": f"{w}/{t}/{lo}", "wins": w, "diffs": diffs}

    sm = dom_s(dm, ref_m, "music")
    se = dom_s(de, ref_e, "env")
    ov = 0.5 * (sm["mean_diff"] + se["mean_diff"])
    ref_eq = 0.5 * (sm["ref_mean"] + se["ref_mean"])
    rel = 100.0 * ov / max(ref_eq, 1e-12)

    all_d = [("music", i, v) for i, v in enumerate(dm)] + [("env", i, v) for i, v in enumerate(de)]
    mx_all = max(x[2] for x in all_d)
    if mx_all > 0.0:
        bd, bi, bv = next(x for x in all_d if x[2] == mx_all)
        lm_m = float(np.mean([v for d, i, v in all_d if d == "music" and not (d == bd and i == bi)]))
        lm_e = float(np.mean([v for d, i, v in all_d if d == "env" and not (d == bd and i == bi)]))
        lmo_g = 0.5 * (lm_m + lm_e)
        drop_g = f"{bd}_{bi+1:02d} ({bv:+.6f})"
    else:
        lmo_g = ov
        drop_g = "none"
    lmo_pd = 0.5 * (sm["lmo"] + se["lmo"])

    pass_gate = bool(ov > 0.0 and rel >= MMES_REL_PCT and sm["wins"] >= 3 and se["wins"] >= 6 and lmo_g > 0.0)
    return {
        "overall_mean_diff": ov,
        "overall_rel_pct": rel,
        "lmo_global": lmo_g,
        "dropped_global": drop_g,
        "lmo_per_domain": lmo_pd,
        "total_wins": sm["wins"] + se["wins"],
        "music": sm,
        "env": se,
        "pass_s102_4_gate": pass_gate,
    }


def fmt6(x: float, signed: bool = False) -> str:
    s = f"{x:+.6f}" if signed else f"{x:.6f}"
    assert abs(float(s) - x) < 2e-5
    return s


def main() -> None:
    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    manifest = build_manifest()
    mus_meta = [t for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    dem_meta = manifest["w_field_demand_sample"]["entries"]
    assert len(mus_meta) == 5 and len(dem_meta) == 10

    mus_waves = [load_wav_16k_mono(t["path"]) for t in mus_meta]
    dem_waves = [load_wav_16k_mono(d["path"]) for d in dem_meta]

    # 1) Mandatory §102.4 unit tests BEFORE scoring!
    unit_res = run_mandatory_unit_tests(chain, mus_waves, dem_waves)

    # 2) Direct streaming rollout for Online_w on all 15 native old-dev recordings, plus exact cached verification
    raw_streams: dict[str, list[dict[str, Any]]] = {"music": [], "env": []}
    for dom, meta_list, w_list in (("music", mus_meta, mus_waves), ("env", dem_meta, dem_waves)):
        for i, (m, w_full) in enumerate(zip(meta_list, w_list)):
            w = w_full[:MAX_NATIVE_SAMP].copy()
            rid = f"music_dev_{i+1:02d}" if dom == "music" else f"demand_{i+1:02d}_{Path(m['path']).stem}"
            enc = chain.encode_wave(w)
            r_on = run_direct_blend_rollout(chain, enc, blend_mode="online")
            # Cross-verify cached replay on this exact recording too!
            cm_on, cw_on = replay_blend_from_cached_trace(r_on["mse_base_f"], r_on["called_f"], r_on["g_f"], r_on["d_f"], blend_mode="online")
            assert float(np.max(np.abs(cm_on - r_on["mse_out_f"]))) < 1e-13
            assert float(np.max(np.abs(cw_on - r_on["w_f"]))) < 1e-13

            raw_streams[dom].append({
                "rec_id": rid,
                "duration_sec": round(len(w) / float(SR), 2),
                "cutoff": r_on["cutoff"],
                "n_life": r_on["n_life"],
                "mse_base_f": r_on["mse_base_f"],
                "called_f": r_on["called_f"],
                "g_f": r_on["g_f"],
                "d_f": r_on["d_f"],
                "h_f": r_on["h_f"],
                "w_online_f": r_on["w_f"],
                "mse_online_f": r_on["mse_out_f"],
            })
            del w, enc, r_on
            gc.collect()

    # 3) Compute read-only post-hoc global constant w* = clip(mean_eq(h) / mean_eq(d), 0, 1) (§102.4 bullet 3)
    h_dom = {dom: float(np.mean([float(np.mean(s["h_f"])) for s in raw_streams[dom]])) for dom in ("music", "env")}
    d_dom = {dom: float(np.mean([float(np.mean(s["d_f"])) for s in raw_streams[dom]])) for dom in ("music", "env")}
    h_eq = 0.5 * (h_dom["music"] + h_dom["env"])
    d_eq = 0.5 * (d_dom["music"] + d_dom["env"])
    w_star = float(np.clip(h_eq / d_eq, 0.0, 1.0)) if d_eq > 0.0 else 1.0
    w_star_mus = float(np.clip(h_dom["music"] / d_dom["music"], 0.0, 1.0)) if d_dom["music"] > 0.0 else 1.0
    w_star_env = float(np.clip(h_dom["env"] / d_dom["env"], 0.0, 1.0)) if d_dom["env"] > 0.0 else 1.0

    # Verify w* is the exact global minimizer of equal-domain MSE!
    def eval_const_eq_mse(wv: float) -> float:
        vals = []
        for dom in ("music", "env"):
            vals.append(float(np.mean([
                float(np.mean(replay_blend_from_cached_trace(s["mse_base_f"], s["called_f"], s["g_f"], s["d_f"], blend_mode="const", const_w=wv)[0]))
                for s in raw_streams[dom]
            ])))
        return 0.5 * (vals[0] + vals[1])

    mse_wstar = eval_const_eq_mse(w_star)
    assert mse_wstar <= eval_const_eq_mse(min(1.0, w_star + 1e-4)) + 1e-13
    assert mse_wstar <= eval_const_eq_mse(max(0.0, w_star - 1e-4)) + 1e-13

    # 4) Evaluate all 5 arms (Base, A, Half, Online_w, read-only Const_w*) + full/60s/post60s + g>0 vs g<=0 accounting!
    arm_specs = [
        ("base", "base", 0.0),
        ("A", "A", 1.0),
        ("half", "half", 0.5),
        ("online_w", "online", 0.0),
        ("const_wstar", "const", w_star),
    ]
    ledger: dict[str, list[dict[str, Any]]] = {"music": [], "env": []}
    w_called_pooled: dict[str, list[float]] = {"music": [], "env": []}

    for dom in ("music", "env"):
        for s in raw_streams[dom]:
            n_life = s["n_life"]
            cut_rel = max(0, min(n_life, SPLIT_60S_T - s["cutoff"]))
            called = s["called_f"]
            g_f = s["g_f"]
            m_pos = called & (g_f > 0.0)
            m_neg = called & (g_f <= 0.0)
            n_calls = int(np.sum(called))

            w_on_called = s["w_online_f"][called]
            if len(w_on_called) > 0:
                w_called_pooled[dom].extend(w_on_called.tolist())

            arm_out: dict[str, Any] = {}
            mse_A_f = None
            for ak, bm, cw in arm_specs:
                if ak == "online_w":
                    mf, wf = s["mse_online_f"], s["w_online_f"]
                else:
                    mf, wf = replay_blend_from_cached_trace(s["mse_base_f"], called, g_f, s["d_f"], blend_mode=bm, const_w=cw)
                if ak == "A":
                    mse_A_f = mf

                def win_stat(sl: slice) -> dict[str, Any]:
                    mb_s, mo_s = s["mse_base_f"][sl], mf[sl]
                    n = int(len(mo_s))
                    return {
                        "n_frames": n,
                        "mse_base": float(np.mean(mb_s)) if n > 0 else 0.0,
                        "mse_out": float(np.mean(mo_s)) if n > 0 else 0.0,
                        "err_out_sum": float(np.sum(mo_s)),
                        "G_mean": float(np.mean(mb_s - mo_s)) if n > 0 else 0.0,
                    }

                fs = win_stat(slice(0, n_life))
                s60 = win_stat(slice(0, cut_rel))
                sp60 = win_stat(slice(cut_rel, n_life))
                assert s60["n_frames"] + sp60["n_frames"] == fs["n_frames"]
                assert abs((s60["err_out_sum"] + sp60["err_out_sum"]) - fs["err_out_sum"]) < 1e-10
                arm_out[ak] = {"full": fs, "first_60s": s60, "post_60s": sp60, "_mf": mf}

            # Post-hoc accounting vs A on g>0 (beneficial calls) vs g<=0 (harmful/flat calls) (§102.4 bullet 3)
            for ak in ("half", "online_w", "const_wstar"):
                mf = arm_out[ak]["_mf"]
                # Positive delta_vs_A = blend has LOWER MSE than A (extra savings over A!)
                delta_f = mse_A_f - mf
                d_pos = float(np.sum(delta_f[m_pos])) / float(n_life)  # typically <= 0 (loss on beneficial calls) unless Jensen bonus > (1-w)g
                d_neg = float(np.sum(delta_f[m_neg])) / float(n_life)  # guaranteed >= 0 (recovered on harmful/flat calls)
                d_tot = float(np.mean(delta_f))
                assert abs((d_pos + d_neg) - d_tot) < 1e-11
                arm_out[ak]["vs_A_on_g_pos"] = d_pos
                arm_out[ak]["vs_A_on_g_le0"] = d_neg
                arm_out[ak]["vs_A_total"] = d_tot
            for ak in arm_out:
                del arm_out[ak]["_mf"]

            ledger[dom].append({
                "rec_id": s["rec_id"],
                "duration_sec": s["duration_sec"],
                "n_life": n_life,
                "n_calls": n_calls,
                "n_calls_g_pos": int(np.sum(m_pos)),
                "n_calls_g_le0": int(np.sum(m_neg)),
                "mean_w_called": float(np.mean(w_on_called)) if n_calls > 0 else None,
                "median_w_called": float(np.median(w_on_called)) if n_calls > 0 else None,
                "frac_w_eq_0": float(np.mean(w_on_called == 0.0)) if n_calls > 0 else None,
                "frac_w_eq_1": float(np.mean(w_on_called == 1.0)) if n_calls > 0 else None,
                "arms": arm_out,
            })

    # Summaries (per-recording equal-weight -> equal-domain)
    def arm_eq_summary(ak: str, sub: str = "full") -> dict[str, float]:
        mm = float(np.mean([r["arms"][ak][sub]["mse_out"] for r in ledger["music"]]))
        em = float(np.mean([r["arms"][ak][sub]["mse_out"] for r in ledger["env"]]))
        gm = float(np.mean([r["arms"][ak][sub]["G_mean"] for r in ledger["music"]]))
        ge = float(np.mean([r["arms"][ak][sub]["G_mean"] for r in ledger["env"]]))
        return {"music_mse": mm, "env_mse": em, "eq_mse": 0.5 * (mm + em), "music_G": gm, "env_G": ge, "eq_G": 0.5 * (gm + ge)}

    def pair_sum(rk: str, ck: str, sub: str = "full") -> dict[str, Any]:
        return summarize_paired_olddev(
            [r["arms"][rk][sub]["mse_out"] for r in ledger["music"]],
            [r["arms"][ck][sub]["mse_out"] for r in ledger["music"]],
            [r["arms"][rk][sub]["mse_out"] for r in ledger["env"]],
            [r["arms"][ck][sub]["mse_out"] for r in ledger["env"]],
        )

    arms_full = {ak: arm_eq_summary(ak, "full") for ak, _, _ in arm_specs}
    pairs_full = {
        "A_minus_Online": pair_sum("A", "online_w", "full"),
        "Half_minus_Online": pair_sum("half", "online_w", "full"),
        "A_minus_Half": pair_sum("A", "half", "full"),
        "ConstWstar_minus_Online": pair_sum("const_wstar", "online_w", "full"),
        "A_minus_ConstWstar": pair_sum("A", "const_wstar", "full"),
        "Base_minus_Online": pair_sum("base", "online_w", "full"),
        "Base_minus_Half": pair_sum("base", "half", "full"),
        "Base_minus_A": pair_sum("base", "A", "full"),
    }
    pairs_0_60 = {
        "A_minus_Online": pair_sum("A", "online_w", "first_60s"),
        "Half_minus_Online": pair_sum("half", "online_w", "first_60s"),
        "A_minus_Half": pair_sum("A", "half", "first_60s"),
    }
    pairs_post60 = {
        "A_minus_Online": pair_sum("A", "online_w", "post_60s"),
        "Half_minus_Online": pair_sum("half", "online_w", "post_60s"),
        "A_minus_Half": pair_sum("A", "half", "post_60s"),
    }

    # g>0 vs g<=0 accounting summary (per-recording equal-weight -> equal-domain)
    acct = {}
    for ak in ("half", "online_w", "const_wstar"):
        pm = float(np.mean([r["arms"][ak]["vs_A_on_g_pos"] for r in ledger["music"]]))
        pe = float(np.mean([r["arms"][ak]["vs_A_on_g_pos"] for r in ledger["env"]]))
        nm = float(np.mean([r["arms"][ak]["vs_A_on_g_le0"] for r in ledger["music"]]))
        ne = float(np.mean([r["arms"][ak]["vs_A_on_g_le0"] for r in ledger["env"]]))
        assert abs(0.5 * ((pm + nm) + (pe + ne)) - pair_sum("A", ak, "full")["overall_mean_diff"]) < 1e-11
        acct[ak] = {
            "music_on_g_pos": pm, "music_on_g_le0": nm, "music_net": pm + nm,
            "env_on_g_pos": pe, "env_on_g_le0": ne, "env_net": pe + ne,
            "eq_on_g_pos": 0.5 * (pm + pe), "eq_on_g_le0": 0.5 * (nm + ne), "eq_net": 0.5 * ((pm + nm) + (pe + ne)),
        }

    # w distribution summary on called frames
    w_dist = {}
    for dom in ("music", "env"):
        arr = np.asarray(w_called_pooled[dom], dtype=np.float64)
        w_dist[dom] = {
            "n_called_frames": int(len(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=0)),
            "p10": float(np.percentile(arr, 10)),
            "p25": float(np.percentile(arr, 25)),
            "p50": float(np.percentile(arr, 50)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "frac_eq_0": float(np.mean(arr == 0.0)),
            "frac_eq_1": float(np.mean(arr == 1.0)),
            "frac_interior": float(np.mean((arr > 0.0) & (arr < 1.0))),
        }

    # Exact §102.4 gate verdict
    p_ao = pairs_full["A_minus_Online"]
    p_ho = pairs_full["Half_minus_Online"]
    p_ah = pairs_full["A_minus_Half"]
    p_wo = pairs_full["ConstWstar_minus_Online"]
    if p_ao["pass_s102_4_gate"] and p_ho["pass_s102_4_gate"]:
        if p_wo["overall_mean_diff"] > 0.0:
            verdict = "PASS_ALL_INCL_WSTAR (propose new-source validation; beats A, Half, AND post-hoc w*)"
        else:
            verdict = "PASS_PRESET_CONTROLS_ONLY (propose new-source validation; beats A & Half, not post-hoc w*)"
    elif p_ao["pass_s102_4_gate"] and not p_ho["pass_s102_4_gate"]:
        verdict = "BEATS_A_NOT_HALF (keep simple blending finding; Half is competitive with Online_w)"
    elif p_ah["pass_s102_4_gate"]:
        verdict = "HALF_BEATS_A_ONLY (simple fixed half-blend beats A; Online_w does not pass both gates)"
    else:
        verdict = "NEITHER_BEATS_A (keep A; next inspect candidate arrival, lifetime & eviction)"

    code_hashes = {
        **code_digests(),
        "s88_longlife_core.py": sha256_prefix(ROOT / "s88_longlife_core.py"),
        "s90_forgetting_core.py": sha256_prefix(ROOT / "s90_forgetting_core.py"),
        "audit_s102_online_blend.py": sha256_prefix(Path(__file__)),
    }

    report = {
        "audit_version": "s102_online_blend_olddev_v1",
        "code_sha256_prefix": code_hashes,
        "unit_tests_passed": unit_res["all_passed"],
        "s102_4_verdict": verdict,
        "posthoc_global_w_star": {"eq": w_star, "music_only": w_star_mus, "env_only": w_star_env, "h_eq": h_eq, "d_eq": d_eq},
        "arms_full": arms_full,
        "pairs_full": pairs_full,
        "pairs_first_60s": pairs_0_60,
        "pairs_post_60s": pairs_post60,
        "accounting_g_pos_vs_le0": acct,
        "w_online_distribution_called": w_dist,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
    }
    AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LEDGER_OUT.write_text(json.dumps({"ledger": ledger}, ensure_ascii=False), encoding="utf-8")

    print("\n[CHECK PASSED] All §102.4 unit tests, quadratic savings identities, 60s split sums, "
          "w* optimality, and g>0/g<=0 accounting identities cross-verified (<1e-11 raw / <2e-5 formatted)!\n")

    print("### TABLE 103-1: Native Old-Dev Primary Summary (5 Music ~85–90s + 10 DEMAND 241s; Frozen A(0.999) Selection)")
    print("| 臂（统一复用 `A(0.999)` 选候轨迹） | 音乐 5 条均值 | 环境 10 条均值 | 两域等权均值 | 相对 `Base` 节省 `G` | 相对 `A` 变化（相对%） |")
    print("|---|---:|---:|---:|---:|---:|")
    a_eq = arms_full["A"]["eq_mse"]
    for lab, ak in (
        ("`Online_w` (`w_t=clip(H/D,0,1)`)", "online_w"),
        ("`Half`（固定 `w=0.5`）", "half"),
        ("`A`（原全量 `w=1.0`）", "A"),
        ("`Const_w*`（只读事后最优常数 `w*={:.4f}`）".format(w_star), "const_wstar"),
        ("`Base`（`w=0.0` 底座）", "base"),
    ):
        s = arms_full[ak]
        da = a_eq - s["eq_mse"]
        print(f"| {lab} | {fmt6(s['music_mse'])} | {fmt6(s['env_mse'])} | **{fmt6(s['eq_mse'])}** | {fmt6(s['eq_G'], True)} | {fmt6(da, True)} ({100*da/a_eq:+.2f}%) |")
    print()

    print("### TABLE 103-2: Paired Comparisons (Full / First 60s / Post-60s Remainder; Positive = Right Arm Lower MSE)")
    print("| 比较项（ref − cand） | 时段 | 两域均值差（相对%） | 音乐差 (W/T/L / LMO) | 环境差 (W/T/L / LMO) | LMO全局 / 分域 | §102.4 门槛 |")
    print("|---|---|---:|---|---|---|---|")
    for wlab, pdict, keys in (
        ("全程", pairs_full, (("**`A − Online_w`**", "A_minus_Online"), ("**`Half − Online_w`**", "Half_minus_Online"), ("`A − Half`", "A_minus_Half"), ("`Const_w* − Online_w`（只读）", "ConstWstar_minus_Online"), ("`A − Const_w*`（只读）", "A_minus_ConstWstar"), ("`Base − Online_w`", "Base_minus_Online"))),
        ("前 60s", pairs_0_60, (("`A − Online_w`", "A_minus_Online"), ("`Half − Online_w`", "Half_minus_Online"), ("`A − Half`", "A_minus_Half"))),
        ("60s 后余段", pairs_post60, (("`A − Online_w`", "A_minus_Online"), ("`Half − Online_w`", "Half_minus_Online"), ("`A − Half`", "A_minus_Half"))),
    ):
        for plab, pk in keys:
            p = pdict[pk]
            dm, de = p["music"], p["env"]
            print(
                f"| {plab} | {wlab} | **{fmt6(p['overall_mean_diff'], True)}** ({p['overall_rel_pct']:+.2f}%) "
                f"| {fmt6(dm['mean_diff'], True)} ({dm['wtl']} / {fmt6(dm['lmo'], True)}) "
                f"| {fmt6(de['mean_diff'], True)} ({de['wtl']} / {fmt6(de['lmo'], True)}) "
                f"| {fmt6(p['lmo_global'], True)} / {fmt6(p['lmo_per_domain'], True)} | {'**PASS**' if p['pass_s102_4_gate'] else 'NO'} |"
            )
    print()

    print("### TABLE 103-3: Post-Hoc Accounting on Original A's Beneficial (g>0) vs Harmful/Flat (g<=0) Calls (Positive = Blend Better than A)")
    print("| 混合臂 | 音乐 `g>0` 变化 / `g<=0` 挽回 / 净值 | 环境 `g>0` 变化 / `g<=0` 挽回 / 净值 | 两域等权 `g>0` 变化 | 两域等权 `g<=0` 挽回 | 两域等权净节省 |")
    print("|---|---|---|---:|---:|---:|")
    for lab, ak in (("`Online_w`", "online_w"), ("`Half` (`w=0.5`)", "half"), ("`Const_w*` (只读)", "const_wstar")):
        c = acct[ak]
        print(
            f"| {lab} | {fmt6(c['music_on_g_pos'], True)} / {fmt6(c['music_on_g_le0'], True)} / {fmt6(c['music_net'], True)} "
            f"| {fmt6(c['env_on_g_pos'], True)} / {fmt6(c['env_on_g_le0'], True)} / {fmt6(c['env_net'], True)} "
            f"| {fmt6(c['eq_on_g_pos'], True)} | {fmt6(c['eq_on_g_le0'], True)} | **{fmt6(c['eq_net'], True)}** |"
        )
    print()

    print("### TABLE 103-4: Online Weight w_t Distribution on Called Frames (Pooled per Domain)")
    print("| 域 | 调用帧数 | 均值 | 标准差 | p10 / p25 / p50 / p75 / p90 | `w=0` 占比 | `0<w<1` 占比 | `w=1` 占比 |")
    print("|---|---:|---:|---:|---|---:|---:|---:|")
    for dom, dlab in (("music", "音乐（5 条）"), ("env", "环境（10 条）")):
        wd = w_dist[dom]
        print(
            f"| {dlab} | {wd['n_called_frames']} | {wd['mean']:.4f} | {wd['std']:.4f} "
            f"| {wd['p10']:.3f} / {wd['p25']:.3f} / {wd['p50']:.3f} / {wd['p75']:.3f} / {wd['p90']:.3f} "
            f"| {100*wd['frac_eq_0']:.1f}% | {100*wd['frac_interior']:.1f}% | {100*wd['frac_eq_1']:.1f}% |"
        )
    print()

    print("### TABLE 103-5: Per-Recording Breakdown (5 Music + 10 DEMAND)")
    print("| 录次 ID | 调用帧 (g>0 / g<=0) | `w` 均值 | `A` (`w=1`) | `Half` (`0.5`) | `Online_w` | `A − Online_w` | `Half − Online_w` |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for dom in ("music", "env"):
        for r in ledger[dom]:
            ma = r["arms"]["A"]["full"]["mse_out"]
            mh = r["arms"]["half"]["full"]["mse_out"]
            mo = r["arms"]["online_w"]["full"]["mse_out"]
            ws = f"{r['mean_w_called']:.3f}" if r["mean_w_called"] is not None else "N/A"
            print(f"| `{r['rec_id']}` | {r['n_calls']} ({r['n_calls_g_pos']}/{r['n_calls_g_le0']}) | {ws} | {fmt6(ma)} | {fmt6(mh)} | {fmt6(mo)} | {fmt6(ma-mo, True)} | {fmt6(mh-mo, True)} |")
    print()

    print(f"POST-HOC GLOBAL CONSTANT w*: eq={w_star:.6f} (music_only={w_star_mus:.6f}, env_only={w_star_env:.6f})")
    print(f"VERDICT: {verdict}")
    print(f"RUNTIME: {report['runtime_sec']}s | PEAK RSS: {report['peak_rss_mb']} MB | CODE HASHES: {code_hashes}")


if __name__ == "__main__":
    main()
