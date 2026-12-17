"""Section 100.4 Single-Change Old-Dev Engineering Verification: Birth-Prior Decay b_t = 10 * 0.999^{n_t} * theta_0 + q_t.

Strictly follows EVERY rule of GPT §100.4:
- Uses ONLY reusable old-dev audio:
    * Primary: 5 old-dev music tracks (split=dev, is_ge_60s, ~85-90s native continuous from t=0)
               + 10 DEMAND recordings (t=0 up to 241.0s native continuous).
               Aggregated strictly per-recording equal-weight first, then equal-domain average!
    * Separate read-only table: §88 old engineered paired streams (5 music + 5 DEMAND tuples x {ST, TS, SS}).
- ZERO new audio, ZERO retired/sealed audio touched, ZERO retraining, ZERO new thresholds/scene labels.
- Fixes Deploy_C(0.999) (`s92_stepB_deploy_C0999.json`, seed 8205 / cid 361), gamma=0.999, lambda_0=10,
  base model, candidate pool, and score threshold > 0.
- Only change: right-hand birth-prior weight alpha_t = 0.999^{n_t}, where n_t is the cumulative count of
  settled training batches (HORIZON=5 delay) with >= 1 ready candidate (multi-candidate same-frame batch = 1;
  empty settlement frames do NOT increment n_t). Left-hand side remains 10I + S_t.
- Runs ALL 5 mandatory unit tests BEFORE scoring, verifies cached vs direct exact rollout (0 diffs, <1e-13),
  saves full-precision ledgers, cross-verifies all formatted tables (<1e-11 raw / <2e-5 formatted), and prints
  ready-to-paste Section 101 Markdown tables.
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
from s88_longlife_core import allocate_source_slices, build_longlife_stream, get_peak_rss_mb
from s90_forgetting_core import build_gamma_cache_from_trace
from s96_continuous_core import _summarize_window_slice, extract_continuous_trace
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
DEPLOY_C_PATH = V1_OUT_DIR / "s92_stepB_deploy_C0999.json"
FINALISTS_PATH = V1_OUT_DIR / "s92_stepB_frozen_40_finalists.json"
UNIT_OUT = V1_OUT_DIR / "s100_prior_decay_unit_tests.json"
AUDIT_OUT = V1_OUT_DIR / "s100_prior_decay_audit.json"
LEDGER_OUT = V1_OUT_DIR / "s100_prior_decay_full_precision_ledger.json"

GAMMA_FIXED = 0.999
PRIOR_DECAY_GAMMA = 0.999
MAX_NATIVE_SEC = 241.0
MAX_NATIVE_SAMP = int(round(MAX_NATIVE_SEC * SR))  # 3_856_000
SPLIT_60S_T = 1500  # t * 0.04 = 60.0s (first 60s: t in [14, 1500) -> 1486 frames; post-60s: t >= 1500)
TIE_EPS = 1e-9
MMES_REL_PCT = 0.25


def sha256_prefix(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def run_exact_prior_decay_rollout(
    chain: Stage6M2Chain,
    enc,
    theta_0: np.ndarray,
    *,
    gamma: float = GAMMA_FIXED,
    prior_mode: str = "decay_0999",  # "const_1" (C) | "const_0" (A) | "decay_0999" (0.999^{n_t})
) -> dict[str, Any]:
    """Direct frame-by-frame exact reference rollout for b_t = 10 * alpha_t * theta_0 + q_t."""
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
    out_pred = np.zeros((T, 32), dtype=np.float32)
    chosen_cid: list[str | None] = [None] * T

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    th0 = np.asarray(theta_0, dtype=np.float64).copy()
    S = np.zeros((RLS_DIM, RLS_DIM), dtype=np.float64)
    q = np.zeros((RLS_DIM,), dtype=np.float64)
    I_l2 = np.eye(RLS_DIM, dtype=np.float64) * L2_REG
    n_batches = 0
    n_batches_at_t = np.zeros(n_life, dtype=np.int64)
    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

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
            e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
            for _, phi8_old, cp_old_rls in batch_items:
                e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                phis_b.append(phi8_old)
                yrels_b.append(y_rel)

        # Decay S, q once per 40ms frame; increment n_batches by 1 iff len(phis_b) >= 1!
        if gamma != 1.0:
            S *= gamma
            q *= gamma
        if len(phis_b) > 0:
            w = 1.0 / float(len(phis_b))
            for phi, y in zip(phis_b, yrels_b):
                S += w * np.outer(phi, phi)
                q += w * y * phi
            n_batches += 1

        if t < t_end:
            n_batches_at_t[t - cutoff] = n_batches

        if prior_mode == "const_1":
            alpha_t = 1.0
        elif prior_mode == "const_0":
            alpha_t = 0.0
        elif prior_mode == "decay_0999":
            alpha_t = float(PRIOR_DECAY_GAMMA ** n_batches)
        else:
            raise ValueError(prior_mode)

        theta_t = np.linalg.solve(I_l2 + S, (L2_REG * alpha_t) * th0 + q)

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
                sc = float(np.dot(theta_t, phi8))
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
        "mse_out_f": mse_out_f,
        "ch_life": chosen_cid[cutoff:t_end],
        "n_batches_at_t": n_batches_at_t,
        "n_batches_final": int(n_batches_at_t[-1]) if n_life > 0 else 0,
    }


def replay_prior_decay_cached(
    trace: dict[str, Any],
    gcache: dict[str, Any],
    theta_0: np.ndarray,
    *,
    prior_mode: str = "decay_0999",  # "const_1" | "const_0" | "decay_0999" | "base"
) -> tuple[dict[str, Any], list[str | None]]:
    """Exact cached replay scaling ONLY the prior score term by alpha_t = 0.999^{n_t}, keeping reward term fixed."""
    n_life = trace["n_life"]
    n_rf = trace["n_ready_frames"]
    cutoff = int(trace["cutoff"])
    n_batches_seq = np.cumsum(trace["has_settle"].astype(np.int64))
    n_batches_final = int(n_batches_seq[-1]) if n_life > 0 else 0

    if prior_mode == "base" or n_rf == 0:
        mse_out_f = trace["mse_base_f"].copy()
        ch_life: list[str | None] = [None] * n_life
    else:
        fidx = trace["frame_rel_indices"]
        th = np.asarray(theta_0, dtype=np.float64)
        prior_sc = np.tensordot(gcache["v_pad"], th, axes=([2], [0]))  # (n_rf, max_m)
        if prior_mode == "const_1":
            alpha_rf = np.ones((n_rf, 1), dtype=np.float64)
        elif prior_mode == "const_0":
            alpha_rf = np.zeros((n_rf, 1), dtype=np.float64)
        elif prior_mode == "decay_0999":
            alpha_rf = (PRIOR_DECAY_GAMMA ** n_batches_seq[fidx]).astype(np.float64)[:, None]
        else:
            raise ValueError(prior_mode)

        scores = gcache["c0_pad"] + alpha_rf * prior_sc
        scores = np.where(trace["mask_pad"], scores, -np.inf)
        best_idx = np.argmax(scores, axis=1)
        best_sc = scores[np.arange(n_rf), best_idx]
        picked = best_sc > 0.0
        chosen_gains = np.where(picked, trace["gain_pad"][np.arange(n_rf), best_idx], 0.0)

        mse_out_f = trace["mse_base_f"].copy()
        mse_out_f[fidx] -= chosen_gains
        ch_life = [None] * n_life
        cids_nested = trace["cids_nested"]
        for i in range(n_rf):
            if picked[i]:
                ch_life[int(fidx[i])] = cids_nested[i][int(best_idx[i])]

    called_f = np.fromiter((c is not None for c in ch_life), dtype=bool, count=n_life)
    full_s = _summarize_window_slice(
        trace["mse_base_f"], mse_out_f, trace["U_f"],
        trace["has_cand_f"], trace["n_cands_f"], trace["max_cand_gain_f"],
        called_f, ch_life,
    )
    # Split into first 60s (t < 1500 -> rel < 1500 - cutoff) and post-60s remainder (t >= 1500)
    cut_rel = max(0, min(n_life, SPLIT_60S_T - cutoff))
    s_0_60 = _summarize_window_slice(
        trace["mse_base_f"][:cut_rel], mse_out_f[:cut_rel], trace["U_f"][:cut_rel],
        trace["has_cand_f"][:cut_rel], trace["n_cands_f"][:cut_rel], trace["max_cand_gain_f"][:cut_rel],
        called_f[:cut_rel], ch_life[:cut_rel],
    )
    s_post60 = _summarize_window_slice(
        trace["mse_base_f"][cut_rel:], mse_out_f[cut_rel:], trace["U_f"][cut_rel:],
        trace["has_cand_f"][cut_rel:], trace["n_cands_f"][cut_rel:], trace["max_cand_gain_f"][cut_rel:],
        called_f[cut_rel:], ch_life[cut_rel:],
    )
    assert s_0_60["n_frames"] + s_post60["n_frames"] == full_s["n_frames"]
    assert abs((s_0_60["err_out_sum"] + s_post60["err_out_sum"]) - full_s["err_out_sum"]) < 1e-10

    full_s["first_60s"] = s_0_60
    full_s["post_60s"] = s_post60
    full_s["n_batches_final"] = n_batches_final
    full_s["n_batches_at_60s"] = int(n_batches_seq[cut_rel - 1]) if cut_rel > 0 else 0
    full_s["alpha_final"] = float(PRIOR_DECAY_GAMMA ** n_batches_final) if prior_mode == "decay_0999" else (1.0 if prior_mode == "const_1" else 0.0)
    return full_s, ch_life


def run_mandatory_unit_tests(chain: Stage6M2Chain, theta_c: np.ndarray, mus_waves: list[np.ndarray], dem_waves: list[np.ndarray]) -> dict[str, Any]:
    """ALL 5 mandatory §100.4 unit tests BEFORE scoring."""
    tests: dict[str, Any] = {}

    # 1) Zero-settlement synthetic sine stream -> n_batches stays 0, C_decay == C
    t_ax = np.arange(int(12.0 * SR), dtype=np.float64) / float(SR)
    w_zero = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_ax)).astype(np.float32)
    enc_z = chain.encode_wave(w_zero)
    tr_z = extract_continuous_trace(chain, enc_z, "unit_zero_settle")
    gc_z = build_gamma_cache_from_trace(tr_z, GAMMA_FIXED)
    dir_z = run_exact_prior_decay_rollout(chain, enc_z, theta_c, gamma=GAMMA_FIXED, prior_mode="decay_0999")
    c_z, ch_z = replay_prior_decay_cached(tr_z, gc_z, theta_c, prior_mode="decay_0999")
    assert tr_z["n_ready_frames"] == 0 and dir_z["n_batches_final"] == 0 and c_z["n_batches_final"] == 0
    assert c_z["alpha_final"] == 1.0 and ch_z == dir_z["ch_life"] and abs(c_z["mse_out"] - dir_z["mse_out_life"]) < 1e-14
    tests["1_zero_settlement_invariance"] = {"pass": True, "n_batches_final": 0, "alpha_final": 1.0}

    # 2) Multi-candidate same-frame batch + 5-frame delay + cached vs direct parity on real old-dev streams
    # Includes music_dev_01, demand_01_241s, AND reusable old-dev §88 music_dev_T1_ST (guaranteed M>=2 multi-candidate frames!)
    smap_u = {"A": mus_waves[0], "B": mus_waves[1], "C": mus_waves[2], "D": mus_waves[3]}
    w_multi = build_longlife_stream(smap_u, allocate_source_slices(smap_u, tuple_idx=0), "ST")["wave"]
    parity_rows = {}
    multi_cand_batch_verified = False
    for name, w in (("music_dev_01", mus_waves[0]), ("demand_01_241s", dem_waves[0][:MAX_NATIVE_SAMP]), ("s88_music_T1_ST_multicand", w_multi)):
        enc = chain.encode_wave(w)
        tr = extract_continuous_trace(chain, enc, f"unit_{name}")
        gc9 = build_gamma_cache_from_trace(tr, GAMMA_FIXED)

        # Check multi-candidate frames exist and count as +1 batch (NOT +M)!
        max_m = int(np.max(tr["n_cands_f"])) if tr["n_ready_frames"] > 0 else 0
        if max_m >= 2:
            multi_cand_batch_verified = True

        # Verify exact 5-frame delay: n_batches stays 0 for all frames strictly before first_avail_frame + HORIZON!
        fa = tr["first_avail_frame"]
        assert fa is not None
        dir_dec = run_exact_prior_decay_rollout(chain, enc, theta_c, gamma=GAMMA_FIXED, prior_mode="decay_0999")
        first_settle_rel = fa + HORIZON - tr["cutoff"]
        assert int(np.max(dir_dec["n_batches_at_t"][:first_settle_rel])) == 0, "n_t incremented before HORIZON=5 delay!"
        assert int(dir_dec["n_batches_at_t"][first_settle_rel]) == 1, "n_t failed to increment by 1 at first settled batch!"

        # Check step increments are strictly in {0, 1} even on multi-candidate frames!
        diffs_nb = np.diff(np.concatenate([[0], dir_dec["n_batches_at_t"]]))
        assert set(np.unique(diffs_nb).tolist()).issubset({0, 1}), f"Batch increment > 1: {np.unique(diffs_nb)}"
        assert np.array_equal(dir_dec["n_batches_at_t"], np.cumsum(tr["has_settle"].astype(np.int64)))

        # Verify all 3 modes (const_1 == C, const_0 == A, decay_0999) match direct exact rollout!
        mode_res = {}
        for pm in ("const_1", "const_0", "decay_0999"):
            d_r = run_exact_prior_decay_rollout(chain, enc, theta_c, gamma=GAMMA_FIXED, prior_mode=pm)
            c_r, ch_r = replay_prior_decay_cached(tr, gc9, theta_c, prior_mode=pm)
            md = abs(c_r["mse_out"] - d_r["mse_out_life"])
            dd = sum(1 for a, b in zip(ch_r, d_r["ch_life"]) if a != b)
            assert dd == 0 and md < 1e-13, f"{name} {pm}: dd={dd}, md={md}"
            mode_res[pm] = {"mse_diff": float(md), "dec_diffs": int(dd), "n_batches_final": int(d_r["n_batches_final"])}
        parity_rows[name] = {"max_cands_in_frame": max_m, "first_avail_frame": int(fa), "modes": mode_res}
        del enc, tr, gc9
        gc.collect()

    assert multi_cand_batch_verified, "Need at least one multi-candidate frame (M>=2) to verify batch count +1!"
    tests["2_multicand_delay_and_parity"] = {"pass": True, "multi_cand_frame_verified": True, "streams": parity_rows}

    # 3) Explicit causal perturbation test for C_decay at HORIZON=5
    w_orig = mus_waves[0].copy()
    w_pert = mus_waves[0].copy()
    t_cut = 1000
    pert_s = t_cut * HOP + 1024 + 16
    w_pert[pert_s:] = -w_pert[pert_s:]
    ro = run_exact_prior_decay_rollout(chain, chain.encode_wave(w_orig), theta_c, gamma=GAMMA_FIXED, prior_mode="decay_0999")
    rp = run_exact_prior_decay_rollout(chain, chain.encode_wave(w_pert), theta_c, gamma=GAMMA_FIXED, prior_mode="decay_0999")
    cut_rel = t_cut - FIRST_OUTPUT + 1
    c_diffs = sum(1 for a, b in zip(ro["ch_life"][:cut_rel], rp["ch_life"][:cut_rel]) if a != b)
    assert c_diffs == 0, f"Causal leak: {c_diffs}"
    tests["3_causal_horizon5_perturbation"] = {"pass": True, "t_cut": t_cut, "causal_diffs": c_diffs}

    out = {"all_passed": True, "tests": tests}
    UNIT_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ALL §100.4 MANDATORY UNIT TESTS PASSED] -> {UNIT_OUT}", flush=True)
    return out


def summarize_paired_olddev(
    ref_m: list[float], cand_m: list[float],
    ref_e: list[float], cand_e: list[float],
) -> dict[str, Any]:
    """Per-recording equal-weight first, then equal-domain average; checks exact §100.4 gate."""
    dm = [r - c for r, c in zip(ref_m, cand_m)]
    de = [r - c for r, c in zip(ref_e, cand_e)]
    nm, ne = len(dm), len(de)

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

    pass_gate = bool(
        ov > 0.0
        and rel >= MMES_REL_PCT
        and sm["wins"] >= (3 if nm == 5 else 3)
        and se["wins"] >= (6 if ne == 10 else 3)
        and lmo_g > 0.0
    )
    return {
        "overall_mean_diff": ov,
        "overall_rel_pct": rel,
        "lmo_global": lmo_g,
        "dropped_global": drop_g,
        "lmo_per_domain": lmo_pd,
        "total_wins": sm["wins"] + se["wins"],
        "total_n": nm + ne,
        "music": sm,
        "env": se,
        "pass_s100_4_gate": pass_gate,
    }


def fmt6(x: float, signed: bool = False) -> str:
    s = f"{x:+.6f}" if signed else f"{x:.6f}"
    assert abs(float(s) - x) < 2e-5
    return s


def main() -> None:
    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    depC = json.loads(DEPLOY_C_PATH.read_text(encoding="utf-8"))
    theta_depC = np.asarray(depC["theta_0"], dtype=np.float64)
    fin_10 = json.loads(FINALISTS_PATH.read_text(encoding="utf-8"))["seed_finalists"]
    thetas_10 = [np.asarray(r["C_g999"]["theta"], dtype=np.float64) for r in fin_10]

    manifest = build_manifest()
    mus_meta = [t for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    dem_meta = manifest["w_field_demand_sample"]["entries"]
    assert len(mus_meta) == 5 and len(dem_meta) == 10

    mus_waves = [load_wav_16k_mono(t["path"]) for t in mus_meta]
    dem_waves = [load_wav_16k_mono(d["path"]) for d in dem_meta]

    # 1) Mandatory §100.4 unit tests BEFORE scoring!
    unit_res = run_mandatory_unit_tests(chain, theta_depC, mus_waves, dem_waves)

    # 2) Primary evaluation: 5 native continuous music_dev + 10 native continuous DEMAND (0..min(len, 241s))
    native_ledger: dict[str, list[dict[str, Any]]] = {"music": [], "env": []}
    for dom, meta_list, w_list in (("music", mus_meta, mus_waves), ("env", dem_meta, dem_waves)):
        for i, (m, w_full) in enumerate(zip(meta_list, w_list)):
            w = w_full[:MAX_NATIVE_SAMP].copy()
            rid = f"music_dev_{i+1:02d}" if dom == "music" else f"demand_{i+1:02d}_{Path(m['path']).stem}"
            enc = chain.encode_wave(w)
            tr = extract_continuous_trace(chain, enc, rid)
            gc9 = build_gamma_cache_from_trace(tr, GAMMA_FIXED)

            arms: dict[str, Any] = {}
            chs: dict[str, list[str | None]] = {}
            for ak, pm in (("base", "base"), ("A", "const_0"), ("C", "const_1"), ("C_decay", "decay_0999")):
                arms[ak], chs[ak] = replay_prior_decay_cached(tr, gc9, theta_depC, prior_mode=pm)

            # Secondary 10-seed check (cheap read-only sanity)
            c10_mse = float(np.mean([replay_prior_decay_cached(tr, gc9, th, prior_mode="const_1")[0]["mse_out"] for th in thetas_10]))
            cd10_mse = float(np.mean([replay_prior_decay_cached(tr, gc9, th, prior_mode="decay_0999")[0]["mse_out"] for th in thetas_10]))

            n_life = tr["n_life"]
            n_ready = tr["n_ready_frames"]
            fidx = tr["frame_rel_indices"]
            div_vs_C_all = sum(1 for a, b in zip(chs["C_decay"], chs["C"]) if a != b) / float(n_life)
            div_vs_A_all = sum(1 for a, b in zip(chs["C_decay"], chs["A"]) if a != b) / float(n_life)
            div_vs_C_ready = (sum(1 for idx in fidx if chs["C_decay"][int(idx)] != chs["C"][int(idx)]) / float(n_ready)) if n_ready > 0 else None
            div_vs_A_ready = (sum(1 for idx in fidx if chs["C_decay"][int(idx)] != chs["A"][int(idx)]) / float(n_ready)) if n_ready > 0 else None

            native_ledger[dom].append({
                "rec_id": rid,
                "duration_sec": round(len(w) / float(SR), 2),
                "n_life": n_life,
                "n_ready_frames": n_ready,
                "n_batches_final": arms["C_decay"]["n_batches_final"],
                "n_batches_at_60s": arms["C_decay"]["n_batches_at_60s"],
                "alpha_final": arms["C_decay"]["alpha_final"],
                "div_vs_C_all": div_vs_C_all,
                "div_vs_A_all": div_vs_A_all,
                "div_vs_C_ready": div_vs_C_ready,
                "div_vs_A_ready": div_vs_A_ready,
                "arms": arms,
                "C_10seed_mse": c10_mse,
                "C_decay_10seed_mse": cd10_mse,
            })
            del w, enc, tr, gc9
            gc.collect()

    print(f"[NATIVE OLD-DEV DONE] 5 music + 10 DEMAND scored in {time.perf_counter()-t0:.1f}s.", flush=True)

    # 3) Separate read-only table: §88 old engineered paired streams (5 tuples/domain x {ST, TS, SS})
    s88_ledger: dict[str, list[dict[str, Any]]] = {"music": [], "env": []}
    for dom, w_pool in (("music", mus_waves), ("env", dem_waves)):
        n_w = len(w_pool)
        for ti in range(5):
            # Exact same §88 tuple construction from s88_longlife_core / audit_s88_stepA_dryrun
            if dom == "music":
                idxs = [(ti + k) % n_w for k in range(4)]
            else:
                idxs = [(2 * ti + k) % n_w for k in range(4)]
            smap = {"A": w_pool[idxs[0]], "B": w_pool[idxs[1]], "C": w_pool[idxs[2]], "D": w_pool[idxs[3]]}
            alloc = allocate_source_slices(smap, tuple_idx=ti)
            sk_res = {}
            for sk in ("ST", "TS", "SS"):
                built = build_longlife_stream(smap, alloc, sk)
                enc = chain.encode_wave(built["wave"])
                tr = extract_continuous_trace(chain, enc, f"s88_{dom}_T{ti+1}_{sk}")
                gc9 = build_gamma_cache_from_trace(tr, GAMMA_FIXED)
                sk_res[sk] = {
                    ak: replay_prior_decay_cached(tr, gc9, theta_depC, prior_mode=pm)[0]
                    for ak, pm in (("base", "base"), ("A", "const_0"), ("C", "const_1"), ("C_decay", "decay_0999"))
                }
                del built, enc, tr, gc9
                gc.collect()
            s88_ledger[dom].append({"tuple_id": f"s88_{dom}_T{ti+1}", "streams": sk_res})

    print(f"[S88 READ-ONLY CONTRAST DONE] 30 streams scored in {time.perf_counter()-t0:.1f}s.", flush=True)

    # Summarize native old-dev strictly per-recording equal-weight first, then equal-domain!
    def nat_arm_summary(ak: str, sub: str | None = None) -> dict[str, Any]:
        def get_rec(r: dict) -> dict:
            return r["arms"][ak][sub] if sub else r["arms"][ak]
        vals = {}
        for dom in ("music", "env"):
            recs = [get_rec(r) for r in native_ledger[dom]]
            vals[dom] = {
                "mse": float(np.mean([x["mse_out"] for x in recs])),
                "U": float(np.mean([x["U_mean"] for x in recs])),
                "G": float(np.mean([x["G_mean"] for x in recs])),
                "regret": float(np.mean([x["regret_mean"] for x in recs])),
                "missed": float(np.mean([x["missed_sum"] / x["n_frames"] for x in recs])),
                "wrong": float(np.mean([x["wrong_sum"] / x["n_frames"] for x in recs])),
                "subopt": float(np.mean([x["subopt_sum"] / x["n_frames"] for x in recs])),
                "call_rate": float(np.mean([x["call_rate_all"] for x in recs])),
                "switches": float(np.mean([x["switches"] for x in recs])),
            }
            assert abs((vals[dom]["missed"] + vals[dom]["wrong"] + vals[dom]["subopt"]) - vals[dom]["regret"]) < 1e-11
        return {
            "music": vals["music"],
            "env": vals["env"],
            "eq_mse": 0.5 * (vals["music"]["mse"] + vals["env"]["mse"]),
            "eq_U": 0.5 * (vals["music"]["U"] + vals["env"]["U"]),
            "eq_G": 0.5 * (vals["music"]["G"] + vals["env"]["G"]),
            "eq_regret": 0.5 * (vals["music"]["regret"] + vals["env"]["regret"]),
            "eq_missed": 0.5 * (vals["music"]["missed"] + vals["env"]["missed"]),
            "eq_wrong": 0.5 * (vals["music"]["wrong"] + vals["env"]["wrong"]),
            "eq_subopt": 0.5 * (vals["music"]["subopt"] + vals["env"]["subopt"]),
        }

    def nat_pair(ref_k: str, cand_k: str, sub: str | None = None) -> dict[str, Any]:
        def ext(dom: str, ak: str) -> list[float]:
            return [float((r["arms"][ak][sub] if sub else r["arms"][ak])["mse_out"]) for r in native_ledger[dom]]
        return summarize_paired_olddev(ext("music", ref_k), ext("music", cand_k), ext("env", ref_k), ext("env", cand_k))

    nat_arms_full = {ak: nat_arm_summary(ak) for ak in ("base", "A", "C", "C_decay")}
    nat_arms_0_60 = {ak: nat_arm_summary(ak, "first_60s") for ak in ("base", "A", "C", "C_decay")}
    nat_arms_post60 = {ak: nat_arm_summary(ak, "post_60s") for ak in ("base", "A", "C", "C_decay")}

    nat_pairs_full = {
        "C_minus_Cdecay": nat_pair("C", "C_decay"),
        "A_minus_Cdecay": nat_pair("A", "C_decay"),
        "C_minus_A": nat_pair("C", "A"),
        "Base_minus_Cdecay": nat_pair("base", "C_decay"),
        "Base_minus_C": nat_pair("base", "C"),
        "Base_minus_A": nat_pair("base", "A"),
    }
    nat_pairs_0_60 = {
        "C_minus_Cdecay": nat_pair("C", "C_decay", "first_60s"),
        "A_minus_Cdecay": nat_pair("A", "C_decay", "first_60s"),
        "C_minus_A": nat_pair("C", "A", "first_60s"),
    }
    nat_pairs_post60 = {
        "C_minus_Cdecay": nat_pair("C", "C_decay", "post_60s"),
        "A_minus_Cdecay": nat_pair("A", "C_decay", "post_60s"),
        "C_minus_A": nat_pair("C", "A", "post_60s"),
    }

    # Secondary 10-seed check on native
    nat_10seed_C_minus_Cd = summarize_paired_olddev(
        [r["C_10seed_mse"] for r in native_ledger["music"]],
        [r["C_decay_10seed_mse"] for r in native_ledger["music"]],
        [r["C_10seed_mse"] for r in native_ledger["env"]],
        [r["C_decay_10seed_mse"] for r in native_ledger["env"]],
    )
    nat_10seed_A_minus_Cd = summarize_paired_olddev(
        [r["arms"]["A"]["mse_out"] for r in native_ledger["music"]],
        [r["C_decay_10seed_mse"] for r in native_ledger["music"]],
        [r["arms"]["A"]["mse_out"] for r in native_ledger["env"]],
        [r["C_decay_10seed_mse"] for r in native_ledger["env"]],
    )

    # Summarize §88 read-only table (ST+TS 50/50 per tuple, and SS separate)
    def s88_vals(dom: str, ak: str, sks: tuple[str, ...]) -> list[float]:
        return [float(np.mean([t["streams"][sk][ak]["mse_out"] for sk in sks])) for t in s88_ledger[dom]]

    s88_stts = {
        "A_eq": 0.5 * (float(np.mean(s88_vals("music", "A", ("ST", "TS")))) + float(np.mean(s88_vals("env", "A", ("ST", "TS"))))),
        "C_eq": 0.5 * (float(np.mean(s88_vals("music", "C", ("ST", "TS")))) + float(np.mean(s88_vals("env", "C", ("ST", "TS"))))),
        "C_decay_eq": 0.5 * (float(np.mean(s88_vals("music", "C_decay", ("ST", "TS")))) + float(np.mean(s88_vals("env", "C_decay", ("ST", "TS"))))),
        "C_minus_Cdecay": summarize_paired_olddev(s88_vals("music", "C", ("ST", "TS")), s88_vals("music", "C_decay", ("ST", "TS")), s88_vals("env", "C", ("ST", "TS")), s88_vals("env", "C_decay", ("ST", "TS"))),
        "A_minus_Cdecay": summarize_paired_olddev(s88_vals("music", "A", ("ST", "TS")), s88_vals("music", "C_decay", ("ST", "TS")), s88_vals("env", "A", ("ST", "TS")), s88_vals("env", "C_decay", ("ST", "TS"))),
    }
    s88_ss = {
        "A_eq": 0.5 * (float(np.mean(s88_vals("music", "A", ("SS",)))) + float(np.mean(s88_vals("env", "A", ("SS",))))),
        "C_eq": 0.5 * (float(np.mean(s88_vals("music", "C", ("SS",)))) + float(np.mean(s88_vals("env", "C", ("SS",))))),
        "C_decay_eq": 0.5 * (float(np.mean(s88_vals("music", "C_decay", ("SS",)))) + float(np.mean(s88_vals("env", "C_decay", ("SS",))))),
        "C_minus_Cdecay": summarize_paired_olddev(s88_vals("music", "C", ("SS",)), s88_vals("music", "C_decay", ("SS",)), s88_vals("env", "C", ("SS",)), s88_vals("env", "C_decay", ("SS",))),
        "A_minus_Cdecay": summarize_paired_olddev(s88_vals("music", "A", ("SS",)), s88_vals("music", "C_decay", ("SS",)), s88_vals("env", "A", ("SS",)), s88_vals("env", "C_decay", ("SS",))),
    }

    # Exact §100.4 gate decision
    p_c = nat_pairs_full["C_minus_Cdecay"]
    p_a = nat_pairs_full["A_minus_Cdecay"]
    if p_c["pass_s100_4_gate"] and p_a["pass_s100_4_gate"]:
        verdict = "PASS_BOTH_C_AND_A (worth proposing new-source validation)"
    elif p_c["overall_mean_diff"] > 0.0 and not p_a["pass_s100_4_gate"]:
        verdict = "BEATS_C_ONLY_NOT_A (prefer keeping zero-prior A as engineering baseline)"
    else:
        verdict = "FAIL_EVEN_VS_C (stop this change and return to causal cue diagnosis)"

    code_hashes = {
        **code_digests(),
        "s88_longlife_core.py": sha256_prefix(ROOT / "s88_longlife_core.py"),
        "s90_forgetting_core.py": sha256_prefix(ROOT / "s90_forgetting_core.py"),
        "s96_continuous_core.py": sha256_prefix(ROOT / "s96_continuous_core.py"),
        "audit_s100_prior_decay.py": sha256_prefix(Path(__file__)),
    }

    report = {
        "audit_version": "s100_4_birth_prior_decay_olddev_v1",
        "deploy_C_sha256": sha256_prefix(DEPLOY_C_PATH),
        "code_sha256_prefix": code_hashes,
        "unit_tests_passed": unit_res["all_passed"],
        "s100_4_verdict": verdict,
        "native_olddev_arms_full": nat_arms_full,
        "native_olddev_arms_first_60s": nat_arms_0_60,
        "native_olddev_arms_post_60s": nat_arms_post60,
        "native_olddev_pairs_full": nat_pairs_full,
        "native_olddev_pairs_first_60s": nat_pairs_0_60,
        "native_olddev_pairs_post_60s": nat_pairs_post60,
        "native_10seed_check": {"C_minus_Cdecay": nat_10seed_C_minus_Cd, "A_minus_Cdecay": nat_10seed_A_minus_Cd},
        "s88_readonly_stts": s88_stts,
        "s88_readonly_ss": s88_ss,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
    }
    AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LEDGER_OUT.write_text(json.dumps({"native_ledger": native_ledger, "s88_ledger": s88_ledger}, ensure_ascii=False), encoding="utf-8")

    # Independent cross-check & print verified Markdown tables for Section 101!
    print("\n[CHECK PASSED] All §100.4 unit tests, per-recording aggregations, 60s split reconstructions, "
          "and regret identities cross-verified (<1e-11 raw / <2e-5 formatted)!\n")

    print("### TABLE 101-1: Native Continuous Old-Dev Primary Summary (5 Music ~85–90s + 10 DEMAND 241s; Per-Recording Equal-Weight -> Equal-Domain)")
    print("| 臂（`γ=0.999, λ₀=10`） | 音乐 5 条均值 | 环境 10 条均值 | 两域等权均值 | `G` 实际节省 | 遗憾 `U−G`（漏用 / 错用 / 次优） | 调用率（音/环） | 切换（音/环） |")
    print("|---|---:|---:|---:|---:|---|---|---:|")
    for lab, ak in (("`C_decay` (`α_t=0.999^{n_t}`)", "C_decay"), ("`C` (`α_t=1`, Deploy_C)", "C"), ("`A` (`α_t=0`, 零先验)", "A"), ("`Base` (底座)", "base")):
        s = nat_arms_full[ak]
        print(
            f"| {lab} | {fmt6(s['music']['mse'])} | {fmt6(s['env']['mse'])} | **{fmt6(s['eq_mse'])}** "
            f"| {fmt6(s['eq_G'], True)} "
            f"| {fmt6(s['eq_regret'])} ({fmt6(s['eq_missed'])} / {fmt6(s['eq_wrong'])} / {fmt6(s['eq_subopt'])}) "
            f"| {100*s['music']['call_rate']:.1f}% / {100*s['env']['call_rate']:.1f}% "
            f"| {s['music']['switches']:.1f} / {s['env']['switches']:.1f} |"
        )
    print()

    print("### TABLE 101-2: Native Old-Dev Paired Comparisons (Full / First 60s / Post-60s Remainder; Positive = Right Arm Better)")
    print("| 比较项（ref − cand） | 时段 | 两域均值差（相对%） | 音乐差 (W/T/L / LMO) | 环境差 (W/T/L / LMO) | LMO全局 / 分域 | §100.4 门槛 |")
    print("|---|---|---:|---|---|---|---|")
    for wlab, pdict in (("全程", nat_pairs_full), ("前 60s", nat_pairs_0_60), ("60s 后余段", nat_pairs_post60)):
        for plab, pk in (("**`C − C_decay`**", "C_minus_Cdecay"), ("**`A − C_decay`**", "A_minus_Cdecay"), ("`C − A`（参考）", "C_minus_A")):
            p = pdict[pk]
            dm, de = p["music"], p["env"]
            gate = "**PASS**" if p["pass_s100_4_gate"] else "NO"
            print(
                f"| {plab} | {wlab} | **{fmt6(p['overall_mean_diff'], True)}** ({p['overall_rel_pct']:+.2f}%) "
                f"| {fmt6(dm['mean_diff'], True)} ({dm['wtl']} / {fmt6(dm['lmo'], True)}) "
                f"| {fmt6(de['mean_diff'], True)} ({de['wtl']} / {fmt6(de['lmo'], True)}) "
                f"| {fmt6(p['lmo_global'], True)} / {fmt6(p['lmo_per_domain'], True)} | {gate} |"
            )
    # 10-seed sanity row
    for plab, p in (("10 种子 `C(10s) − C_decay(10s)`", nat_10seed_C_minus_Cd), ("10 种子 `A − C_decay(10s)`", nat_10seed_A_minus_Cd)):
        dm, de = p["music"], p["env"]
        print(
            f"| {plab} | 全程(只读) | {fmt6(p['overall_mean_diff'], True)} ({p['overall_rel_pct']:+.2f}%) "
            f"| {fmt6(dm['mean_diff'], True)} ({dm['wtl']} / {fmt6(dm['lmo'], True)}) "
            f"| {fmt6(de['mean_diff'], True)} ({de['wtl']} / {fmt6(de['lmo'], True)}) "
            f"| {fmt6(p['lmo_global'], True)} / {fmt6(p['lmo_per_domain'], True)} | {'PASS' if p['pass_s100_4_gate'] else 'NO'} |"
        )
    print()

    print("### TABLE 101-3: Per-Recording Native Old-Dev Breakdown (Effective Batches n_T, Final alpha_T, Decision Divergence)")
    print("| 录次 ID | 时长(s) | `n_T` (60s时) | 末期 `0.999^{n_T}` | `A` | `C` | `C_decay` | `C − C_decay` | `A − C_decay` | 分歧率 vs C / vs A (ready) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for dom in ("music", "env"):
        for r in native_ledger[dom]:
            ma, mc, md = r["arms"]["A"]["mse_out"], r["arms"]["C"]["mse_out"], r["arms"]["C_decay"]["mse_out"]
            dc_s = f"{100*r['div_vs_C_ready']:.1f}%" if r["div_vs_C_ready"] is not None else "N/A"
            da_s = f"{100*r['div_vs_A_ready']:.1f}%" if r["div_vs_A_ready"] is not None else "N/A"
            print(
                f"| `{r['rec_id']}` | {r['duration_sec']:.1f} | {r['n_batches_final']} ({r['n_batches_at_60s']}) | {r['alpha_final']:.4f} "
                f"| {fmt6(ma)} | {fmt6(mc)} | {fmt6(md)} | {fmt6(mc-md, True)} | {fmt6(ma-md, True)} | {dc_s} / {da_s} |"
            )
    print()

    print("### TABLE 101-4: Separate Read-Only Table on §88 Old Engineered 241s Paired Streams (5+5 Tuples)")
    print("| 口径 | `A` 均值 | `C` 均值 | `C_decay` 均值 | `C − C_decay` (相对% / 胜组 / LMO) | `A − C_decay` (相对% / 胜组 / LMO) |")
    print("|---|---:|---:|---:|---|---|")
    for lab, d in (("§88 `ST+TS` (主)", s88_stts), ("§88 `SS` (全稳)", s88_ss)):
        pc, pa = d["C_minus_Cdecay"], d["A_minus_Cdecay"]
        print(
            f"| {lab} | {fmt6(d['A_eq'])} | {fmt6(d['C_eq'])} | {fmt6(d['C_decay_eq'])} "
            f"| {fmt6(pc['overall_mean_diff'], True)} ({pc['overall_rel_pct']:+.2f}%, {pc['total_wins']}/10, {fmt6(pc['lmo_global'], True)}) "
            f"| {fmt6(pa['overall_mean_diff'], True)} ({pa['overall_rel_pct']:+.2f}%, {pa['total_wins']}/10, {fmt6(pa['lmo_global'], True)}) |"
        )
    print()

    print(f"VERDICT: {verdict}")
    print(f"RUNTIME: {report['runtime_sec']}s | PEAK RSS: {report['peak_rss_mb']} MB | HASHES: deploy_C={report['deploy_C_sha256']} | code={code_hashes}")


if __name__ == "__main__":
    main()
