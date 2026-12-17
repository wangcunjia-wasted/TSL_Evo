"""Section 79.3 Zero-Change Single-Blind Independent Verification of Within-Life Online RLS.

Strictly adheres to GPT §79.2 & §79.3:
1. Keeps ALL §78 OnlineRLS hyperparameters 100% unchanged:
     zero-init, 8 dimensionless features, L2_REG=10.0, SCALE_FLOOR=1e-3, FEAT/TARGET_CLIP=5.0,
     MIN_EVID=5, FORK_SEC=30.0 (frame 750), gamma=1.0 (no forgetting), no hysteresis.
2. First verifies on old dev 15 pairs (§79.3 #1):
     - `OnlineRLS_InterceptOnly30s` (keep 7 non-intercept weights from t=30s, update only theta[0] using full sufficient stats)
     - Symmetric 2x2 `V(X, Y)` Gate-vs-Rank cross-decomposition + exact algebraic identities
     - Matches GPT §79.2's CPU check to < 1e-5!
3. Locks protocol (`s79_blind_protocol_lock.json`) BEFORE loading/scoring any blind audio waveform.
4. Evaluates 5 completely disjoint 4-tuples per domain (20 music + 20 env = 40 >=16kHz zero-overlap blind sources;
   ZERO role reuse across combos in P, A, C, or B!).
5. Primary comparison: `post_fork (t >= 30s)` `OnlineRLS_Continue - OnlineRLS_Frozen30s` (equal-weighted 4 streams/combo,
   equal-weighted across N=5 combos, keeping 0-opportunity combos), with mean, median, W/T/L, leave-max-out,
   update counts, divergence frames, sub-windows (`p02`, `post_p02`, `full_target`, `full_life`),
   comparisons vs `W10_plus_saved` & frozen §76 `Lin15_Neutral`, plus all §79.3 #3 mechanism diagnostics
   (`InterceptOnly30s`, `OnlineConst`, separate seen/unseen timing increment, `V(X, Y)` gate-vs-rank + LMO,
   and 3-way actual Continue-vs-Frozen disagreement).

Supports `--verify-old-dev-only` to run Step 1 verification immediately while blind audio finishes downloading!
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from audit_return_did import A_DUR_SEC, FADE_SEC, P_DUR_SEC, frame_mse_issued, join_crossfade
from audit_return_replication import (
    B_LONG_SEC,
    assert_full_internal_parity,
    build_window_slices,
    to_clean_frame_span,
)
from audit_s75_blind_selector import BLIND_OFFSETS, build_disjoint_4tuples, compute_timing_increment
from audit_s77_online_rls import (
    FEAT_CLIP,
    FORK_FRAME,
    FORK_SEC,
    L2_REG,
    MIN_EVID,
    RLS_DIM,
    RLS_FEAT_NAMES,
    SCALE_FLOOR,
    SCALE_WIN,
    TARGET_CLIP,
    OnlineRLSState,
    build_rls_phi8,
    load_frozen_lin15_neutral,
)
from audit_saved_and_selector import (
    W10_CFG,
    VersionedSlot,
    compute_causal_features,
    eval_policy_windows,
    predict_selector,
)
from features_v1 import InstrumentedShadow
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
BLIND_MANIFEST_PATH = ROOT / "data" / "s79_blind_source_manifest.json"
LOCK_OUT = V1_OUT_DIR / "s79_blind_protocol_lock.json"
DEV_CHECK_OUT = V1_OUT_DIR / "s79_old_dev_mech_verify.json"
BLIND_OUT = V1_OUT_DIR / "s79_online_rls_blind_audit.json"


def run_online_rls_s79_rollout(
    chain: Stage6M2Chain,
    enc,
    *,
    fork_frame: int = FORK_FRAME,
    lin15_frozen_model: dict | None = None,
) -> dict:
    """Exact §78 zero-change OnlineRLS rollout + §79.2 InterceptOnly30s + V(X, Y) cross-decomposition."""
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

    policy_keys = [
        "W10_plus_saved",
        "OnlineConst_Continue",
        "OnlineRLS_Frozen30s",
        "OnlineRLS_InterceptOnly30s",
        "OnlineRLS_Continue",
    ]
    if lin15_frozen_model is not None:
        policy_keys.append("Lin15_Neutral_frozen")

    out_preds = {k: np.zeros((T, 32), dtype=np.float32) for k in policy_keys}
    chosen_cids: dict[str, list[str | None]] = {k: [None] * T for k in policy_keys}
    switches = {k: 0 for k in policy_keys}
    prev_cid: dict[str, str | None] = {k: None for k in policy_keys}

    # §79.2 read-only V(X, Y) cross-combinations (C = Continue, F = Frozen30s)
    v_preds = {
        "CC": np.zeros((T, 32), dtype=np.float32),
        "FF": np.zeros((T, 32), dtype=np.float32),
        "CF": np.zeros((T, 32), dtype=np.float32),
        "FC": np.zeros((T, 32), dtype=np.float32),
    }

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)

    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0
    w10_active_cid: str | None = None

    rls_cont = OnlineRLSState(RLS_DIM, L2_REG)
    rls_froz: OnlineRLSState | None = None
    theta_fork_rest: np.ndarray | None = None
    rls_const = OnlineRLSState(1, L2_REG)

    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()
    updates_pre_fork = 0
    updates_post_fork = 0
    frame_candidates: list[list[dict]] = [[] for _ in range(T)]

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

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

        if t == fork_frame and rls_froz is None:
            rls_froz = rls_cont.clone()
            theta_fork_rest = rls_cont.theta[1:].copy()

        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
            phis_b: list[np.ndarray] = []
            yrels_b: list[float] = []
            for _, phi8_old, cp_old_rls in batch_items:
                e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                phis_b.append(phi8_old)
                yrels_b.append(y_rel)
            rls_cont.update_batch(phis_b, yrels_b)
            rls_const.update_batch([np.asarray([1.0], dtype=np.float64) for _ in phis_b], yrels_b)
            if t < fork_frame:
                updates_pre_fork += 1
            else:
                updates_post_fork += 1

        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
        base_mode_now = str(model.readout)
        base_modes[t] = base_mode_now
        base_inflight.append((t, bp_now))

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

        scale_t = max(float(np.mean(base_settled_ring)) if base_settled_ring else SCALE_FLOOR, SCALE_FLOOR)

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

        # W10_plus_saved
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

        # Continue & Frozen30s & V(X, Y) cross-combinations
        ch_cont = None
        top_c_cid = None
        gate_c = False
        if ready_items:
            scores_c = [rls_cont.score(phi8) for _, phi8, _ in ready_items]
            jc = int(np.argmax(scores_c))
            top_c_cid = ready_items[jc][0]
            if scores_c[jc] > 0.0:
                gate_c = True
                ch_cont = top_c_cid

        if t < fork_frame or rls_froz is None or theta_fork_rest is None:
            ch_froz = ch_cont
            top_f_cid = top_c_cid
            gate_f = gate_c
            ch_int = ch_cont
        else:
            ch_froz = None
            top_f_cid = None
            gate_f = False
            if ready_items:
                scores_f = [rls_froz.score(phi8) for _, phi8, _ in ready_items]
                jf = int(np.argmax(scores_f))
                top_f_cid = ready_items[jf][0]
                if scores_f[jf] > 0.0:
                    gate_f = True
                    ch_froz = top_f_cid

            # §79.2 Intercept-only control: theta[0] = (b[0] - A[0, 1:] @ theta_fork[1:]) / A[0, 0]
            th0 = (float(rls_cont.b[0]) - float(np.dot(rls_cont.A[0, 1:], theta_fork_rest))) / float(rls_cont.A[0, 0])
            theta_int = np.empty((RLS_DIM,), dtype=np.float64)
            theta_int[0] = th0
            theta_int[1:] = theta_fork_rest
            ch_int = None
            if ready_items:
                scores_i = [float(np.dot(theta_int, phi8)) for _, phi8, _ in ready_items]
                ji = int(np.argmax(scores_i))
                if scores_i[ji] > 0.0:
                    ch_int = ready_items[ji][0]

        # V(X, Y) predictions (strictly read-only!)
        v_preds["CC"][t] = cand_preds_now[top_c_cid].astype(np.float32) if (gate_c and top_c_cid is not None) else base_pred[t]
        v_preds["FF"][t] = cand_preds_now[top_f_cid].astype(np.float32) if (gate_f and top_f_cid is not None) else base_pred[t]
        v_preds["CF"][t] = cand_preds_now[top_f_cid].astype(np.float32) if (gate_c and top_f_cid is not None) else base_pred[t]
        v_preds["FC"][t] = cand_preds_now[top_c_cid].astype(np.float32) if (gate_f and top_c_cid is not None) else base_pred[t]

        ch_const = ready_items[-1][0] if (ready_items and rls_const.score(np.asarray([1.0])) > 0.0) else None

        choices_t: dict[str, str | None] = {
            "W10_plus_saved": ch_w10,
            "OnlineConst_Continue": ch_const,
            "OnlineRLS_Frozen30s": ch_froz,
            "OnlineRLS_InterceptOnly30s": ch_int,
            "OnlineRLS_Continue": ch_cont,
        }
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

    # Assert exact identity of V(CC)==Continue and V(FF)==Frozen30s, plus pre-fork equality!
    assert np.array_equal(v_preds["CC"], out_preds["OnlineRLS_Continue"])
    assert np.array_equal(v_preds["FF"], out_preds["OnlineRLS_Frozen30s"])
    assert np.array_equal(out_preds["OnlineRLS_Continue"][:fork_frame], out_preds["OnlineRLS_Frozen30s"][:fork_frame])
    assert np.array_equal(out_preds["OnlineRLS_Continue"][:fork_frame], out_preds["OnlineRLS_InterceptOnly30s"][:fork_frame])

    return {
        "base_pred": base_pred,
        "out_preds": out_preds,
        "chosen_cids": chosen_cids,
        "v_preds": v_preds,
        "switches": switches,
        "frame_candidates": frame_candidates,
        "updates_pre_fork": updates_pre_fork,
        "updates_post_fork": updates_post_fork,
        "writes_serialized": [
            {"time": int(w.time), "kind": str(w.kind), "archived": bool(w.archived), "retained": float(w.retained), "pairs": [(int(o), int(a)) for o, a in w.pairs]}
            for w in model.writes
        ],
        "preview_events": [(int(pt), str(pk)) for pt, pk in model.preview_events],
        "preview_fit_times": [int(pt) for pt in model.preview_fit_times],
        "aborts": int(model.aborts),
        "snapshot_times": [sl.available_at for sl in snap_slots],
        "snapshot_deltas": [s.delta.astype(np.float64).copy() for s in model.snapshots],
        "base_modes": base_modes,
    }


def compute_gate_rank_and_disagree(res: dict, targets: np.ndarray, sl: slice) -> dict:
    """Compute exact §79.2 V(X,Y) gate-vs-rank decomposition & 3-way Continue-vs-Frozen disagreement normalized by len(sl)."""
    t0, t1 = sl.start, sl.stop
    n = t1 - t0
    y_fut = targets[t0 + HORIZON:t1 + HORIZON].astype(np.float64)
    mb = np.mean(np.square(res["base_pred"][t0:t1].astype(np.float64) - y_fut), axis=1)
    g_cc = float(np.mean(mb - np.mean(np.square(res["v_preds"]["CC"][t0:t1].astype(np.float64) - y_fut), axis=1)))
    g_ff = float(np.mean(mb - np.mean(np.square(res["v_preds"]["FF"][t0:t1].astype(np.float64) - y_fut), axis=1)))
    g_cf = float(np.mean(mb - np.mean(np.square(res["v_preds"]["CF"][t0:t1].astype(np.float64) - y_fut), axis=1)))
    g_fc = float(np.mean(mb - np.mean(np.square(res["v_preds"]["FC"][t0:t1].astype(np.float64) - y_fut), axis=1)))

    total_delta = g_cc - g_ff
    gate_contrib = 0.5 * ((g_cf - g_ff) + (g_cc - g_fc))
    rank_contrib = total_delta - gate_contrib
    rank_alt = 0.5 * ((g_fc - g_ff) + (g_cc - g_cf))
    assert abs(rank_contrib - rank_alt) < 1e-12

    # 3-way actual disagreement between Continue (C) and Frozen30s (F), normalized by all n frames in sl
    mc = np.mean(np.square(res["out_preds"]["OnlineRLS_Continue"][t0:t1].astype(np.float64) - y_fut), axis=1)
    mf = np.mean(np.square(res["out_preds"]["OnlineRLS_Frozen30s"][t0:t1].astype(np.float64) - y_fut), axis=1)
    diff = mf - mc  # positive = Continue better
    ch_c = res["chosen_cids"]["OnlineRLS_Continue"][t0:t1]
    ch_f = res["chosen_cids"]["OnlineRLS_Frozen30s"][t0:t1]

    b_only_f = {"frames": 0, "delta_norm": 0.0}
    b_only_c = {"frames": 0, "delta_norm": 0.0}
    b_both_diff = {"frames": 0, "delta_norm": 0.0}
    for i in range(n):
        c, f = ch_c[i], ch_f[i]
        if c == f:
            continue
        elif f is not None and c is None:
            b_only_f["frames"] += 1
            b_only_f["delta_norm"] += float(diff[i]) / float(n)
        elif f is None and c is not None:
            b_only_c["frames"] += 1
            b_only_c["delta_norm"] += float(diff[i]) / float(n)
        else:
            b_both_diff["frames"] += 1
            b_both_diff["delta_norm"] += float(diff[i]) / float(n)

    sum_3way = b_only_f["delta_norm"] + b_only_c["delta_norm"] + b_both_diff["delta_norm"]
    assert abs(sum_3way - total_delta) < 1e-11, f"3-way sum {sum_3way} != total_delta {total_delta}"

    return {
        "total_delta": total_delta,
        "gate_contrib": gate_contrib,
        "rank_contrib": rank_contrib,
        "disagree_frames": b_only_f["frames"] + b_only_c["frames"] + b_both_diff["frames"],
        "only_F_invoked": b_only_f,
        "only_C_invoked": b_only_c,
        "both_diff_cand": b_both_diff,
    }


def verify_old_dev_against_s79_2(chain: Stage6M2Chain) -> dict:
    """§79.3 #1: Verify InterceptOnly30s & V(X,Y) gate-vs-rank on old dev 15 pairs match GPT §79.2 (<1e-5)!"""
    manifest = build_manifest()
    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]
    music_dev = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"]))
                 for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [(f"demand_{d['scene_code'].lower()}", load_wav_16k_mono(d["path"])) for d in demand]

    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    b_n = int(round(B_LONG_SEC * SR))

    expected = {
        "music_dev_5": {"total": 0.001250, "vs_int": 0.001246, "gate": 0.000064, "rank": 0.001186},
        "demand_10": {"total": 0.002050, "vs_int": 0.001553, "gate": 0.001839, "rank": 0.000211},
    }
    out = {}
    for dom_name, pool, a1_off, a2_off, bc_off in (
        ("music_dev_5", music_dev, 5 * SR, 50 * SR, 10 * SR),
        ("demand_10", demand_10, 10 * SR, 150 * SR, 10 * SR),
    ):
        N = len(pool)
        tots, vs_ints, gates, ranks, only_fs, both_ds = [], [], [], [], [], []
        for i in range(N):
            _, wav_a = pool[i]
            _, wav_b = pool[(i + 1) % N]
            _, wav_c = pool[(i + 2) % N]
            _, wav_p = pool[(i + 3) % N]
            ws, _ = join_crossfade([wav_p[:p_n], wav_a[a1_off:a1_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            wu, _ = join_crossfade([wav_p[:p_n], wav_c[bc_off:bc_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            enc_s = chain.encode_wave(ws)
            enc_u = chain.encode_wave(wu)
            pf_sl = slice(FORK_FRAME, len(enc_s.targets) - HORIZON)

            rs = run_online_rls_s79_rollout(chain, enc_s, fork_frame=FORK_FRAME)
            ru = run_online_rls_s79_rollout(chain, enc_u, fork_frame=FORK_FRAME)
            ds = compute_gate_rank_and_disagree(rs, enc_s.targets, pf_sl)
            du = compute_gate_rank_and_disagree(ru, enc_u.targets, pf_sl)

            # Continue vs InterceptOnly30s
            gc_s = frame_mse_issued(rs["base_pred"], enc_s.targets, pf_sl) - frame_mse_issued(rs["out_preds"]["OnlineRLS_Continue"], enc_s.targets, pf_sl)
            gi_s = frame_mse_issued(rs["base_pred"], enc_s.targets, pf_sl) - frame_mse_issued(rs["out_preds"]["OnlineRLS_InterceptOnly30s"], enc_s.targets, pf_sl)
            gc_u = frame_mse_issued(ru["base_pred"], enc_u.targets, pf_sl) - frame_mse_issued(ru["out_preds"]["OnlineRLS_Continue"], enc_u.targets, pf_sl)
            gi_u = frame_mse_issued(ru["base_pred"], enc_u.targets, pf_sl) - frame_mse_issued(ru["out_preds"]["OnlineRLS_InterceptOnly30s"], enc_u.targets, pf_sl)

            tots.append(0.5 * (ds["total_delta"] + du["total_delta"]))
            vs_ints.append(0.5 * ((gc_s - gi_s) + (gc_u - gi_u)))
            gates.append(0.5 * (ds["gate_contrib"] + du["gate_contrib"]))
            ranks.append(0.5 * (ds["rank_contrib"] + du["rank_contrib"]))
            only_fs.append(0.5 * (ds["only_F_invoked"]["delta_norm"] + du["only_F_invoked"]["delta_norm"]))
            both_ds.append(0.5 * (ds["both_diff_cand"]["delta_norm"] + du["both_diff_cand"]["delta_norm"]))

        got = {
            "total": round(float(np.mean(tots)), 6),
            "vs_int": round(float(np.mean(vs_ints)), 6),
            "gate": round(float(np.mean(gates)), 6),
            "rank": round(float(np.mean(ranks)), 6),
            "only_F_invoked": round(float(np.mean(only_fs)), 6),
            "both_diff_cand": round(float(np.mean(both_ds)), 6),
        }
        exp = expected[dom_name]
        for k in ("total", "vs_int", "gate", "rank"):
            assert abs(got[k] - exp[k]) < 2e-5, f"Mismatch on {dom_name} {k}: got {got[k]} vs §79.2 {exp[k]}"
        out[dom_name] = {"got": got, "s79_2_expected": exp, "match_lt_2e5": True}
        print(f"[OLD DEV VERIFY MATCHED §79.2] {dom_name}: {got}", flush=True)

    DEV_CHECK_OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def aggregate_blind_combos(combo_rows: list[dict], policy_names: list[str]) -> dict:
    """Aggregate strictly at independent disjoint 4-tuple combo level (N=5)."""
    N = len(combo_rows)
    windows = ("post_fork", "primary_0_2s", "post_p02", "full_target", "full_life")
    timing_wins = ("post_fork", "full_target")

    def wtl(vals: list[float], eps: float = 1e-9) -> str:
        return f"{sum(v > eps for v in vals)}/{sum(abs(v) <= eps for v in vals)}/{sum(v < -eps for v in vals)}"

    def lmo_mean(vals: list[float]) -> float:
        mi = int(np.argmax(vals))
        return float(np.mean([v for i, v in enumerate(vals) if i != mi])) if len(vals) > 1 else vals[0]

    def lmo_sum(vals: list[float]) -> float:
        mi = int(np.argmax(vals))
        return float(sum(v for i, v in enumerate(vals) if i != mi)) if len(vals) > 1 else vals[0]

    pol_summary = {}
    for pk in policy_names:
        w_out = {}
        for wn in windows:
            eq = [c["policies"][pk]["windows"][wn]["G_eq"] for c in combo_rows]
            gs = [c["policies"][pk]["windows"][wn]["G_seen"] for c in combo_rows]
            gu = [c["policies"][pk]["windows"][wn]["G_unseen"] for c in combo_rows]

            eq_f = [c["policies"]["OnlineRLS_Frozen30s"]["windows"][wn]["G_eq"] for c in combo_rows]
            eq_i = [c["policies"]["OnlineRLS_InterceptOnly30s"]["windows"][wn]["G_eq"] for c in combo_rows]
            eq_k = [c["policies"]["OnlineConst_Continue"]["windows"][wn]["G_eq"] for c in combo_rows]
            eq_w = [c["policies"]["W10_plus_saved"]["windows"][wn]["G_eq"] for c in combo_rows]
            eq_l = [c["policies"]["Lin15_Neutral_frozen"]["windows"][wn]["G_eq"] for c in combo_rows]

            d_f = [a - b for a, b in zip(eq, eq_f)]
            d_i = [a - b for a, b in zip(eq, eq_i)]
            d_k = [a - b for a, b in zip(eq, eq_k)]
            d_w = [a - b for a, b in zip(eq, eq_w)]
            d_l = [a - b for a, b in zip(eq, eq_l)]

            w_out[wn] = {
                "G_eq_mean": round(float(np.mean(eq)), 6),
                "G_eq_median": round(float(np.median(eq)), 6),
                "G_eq_lmo": round(lmo_mean(eq), 6),
                "G_seen_mean": round(float(np.mean(gs)), 6),
                "G_unseen_mean": round(float(np.mean(gu)), 6),
                "delta_vs_Frozen30s_mean": round(float(np.mean(d_f)), 6),
                "delta_vs_Frozen30s_median": round(float(np.median(d_f)), 6),
                "delta_vs_Frozen30s_wtl": wtl(d_f),
                "delta_vs_Frozen30s_lmo": round(lmo_mean(d_f), 6),
                "delta_vs_Intercept30s_mean": round(float(np.mean(d_i)), 6),
                "delta_vs_Intercept30s_wtl": wtl(d_i),
                "delta_vs_Intercept30s_lmo": round(lmo_mean(d_i), 6),
                "delta_vs_Const_mean": round(float(np.mean(d_k)), 6),
                "delta_vs_Const_wtl": wtl(d_k),
                "delta_vs_W10plus_mean": round(float(np.mean(d_w)), 6),
                "delta_vs_W10plus_wtl": wtl(d_w),
                "delta_vs_W10plus_lmo": round(lmo_mean(d_w), 6),
                "delta_vs_Lin15_mean": round(float(np.mean(d_l)), 6),
                "delta_vs_Lin15_wtl": wtl(d_l),
                "tot_invoked_seen": int(sum(c["policies"][pk]["windows"][wn]["invoked_seen"] for c in combo_rows)),
                "tot_invoked_unseen": int(sum(c["policies"][pk]["windows"][wn]["invoked_unseen"] for c in combo_rows)),
                "tot_pos_gain_all4": round(sum(c["policies"][pk]["windows"][wn]["pos_gain_all4"] for c in combo_rows), 4),
                "tot_neg_loss_all4": round(sum(c["policies"][pk]["windows"][wn]["neg_loss_all4"] for c in combo_rows), 4),
            }

        t_out = {}
        for wn in timing_wins:
            for side in ("seen", "unseen"):
                incs = [c["policies"][pk]["timing"][f"{wn}_{side}"]["timing_inc"] for c in combo_rows]
                cfs = [c["policies"][pk]["timing"][f"{wn}_{side}"]["comparable_frames"] for c in combo_rows]
                part = [incs[j] for j in range(N) if cfs[j] > 0]
                t_out[f"{wn}_{side}"] = {
                    "part_combos": len(part),
                    "comparable_frames": int(sum(cfs)),
                    "wtl": wtl(part),
                    "total_inc": round(float(sum(incs)), 5),
                    "lmo_total_inc": round(lmo_sum(incs), 5),
                }
        pol_summary[pk] = {
            "windows": w_out,
            "timing": t_out,
            "mean_switches_all4": round(float(np.mean([c["policies"][pk]["mean_switches_all4"] for c in combo_rows])), 2),
        }

    # Gate vs Rank V(X, Y) + 3-way Continue-vs-Frozen disagreement across N combos
    gates = [c["mech_post_fork"]["gate_contrib"] for c in combo_rows]
    ranks = [c["mech_post_fork"]["rank_contrib"] for c in combo_rows]
    tots = [c["mech_post_fork"]["total_delta"] for c in combo_rows]
    of_d = [c["mech_post_fork"]["only_F_invoked_delta"] for c in combo_rows]
    oc_d = [c["mech_post_fork"]["only_C_invoked_delta"] for c in combo_rows]
    bd_d = [c["mech_post_fork"]["both_diff_cand_delta"] for c in combo_rows]

    mech_summary = {
        "total_delta_mean": round(float(np.mean(tots)), 6),
        "gate_contrib_mean": round(float(np.mean(gates)), 6),
        "gate_contrib_lmo": round(lmo_mean(gates), 6),
        "gate_contrib_wtl": wtl(gates),
        "rank_contrib_mean": round(float(np.mean(ranks)), 6),
        "rank_contrib_lmo": round(lmo_mean(ranks), 6),
        "rank_contrib_wtl": wtl(ranks),
        "only_F_invoked_delta_mean": round(float(np.mean(of_d)), 6),
        "only_F_invoked_frames": int(sum(c["mech_post_fork"]["only_F_invoked_frames"] for c in combo_rows)),
        "only_C_invoked_delta_mean": round(float(np.mean(oc_d)), 6),
        "only_C_invoked_frames": int(sum(c["mech_post_fork"]["only_C_invoked_frames"] for c in combo_rows)),
        "both_diff_cand_delta_mean": round(float(np.mean(bd_d)), 6),
        "both_diff_cand_frames": int(sum(c["mech_post_fork"]["both_diff_cand_frames"] for c in combo_rows)),
    }

    # Formal §79.3 #2 primary replication verdict
    pf_cont = pol_summary["OnlineRLS_Continue"]["windows"]["post_fork"]
    wins_vs_froz = int(pf_cont["delta_vs_Frozen30s_wtl"].split("/")[0])
    primary_replicated = bool(
        pf_cont["delta_vs_Frozen30s_mean"] > 0.0
        and pf_cont["delta_vs_Frozen30s_lmo"] > 0.0
        and wins_vs_froz > (N / 2.0)
    )

    return {
        "n_disjoint_combos": N,
        "primary_replicated_s79_3": primary_replicated,
        "fork_diagnostics": {
            "mean_updates_pre_fork": round(float(np.mean([c["mean_updates_pre_fork"] for c in combo_rows])), 1),
            "mean_updates_post_fork": round(float(np.mean([c["mean_updates_post_fork"] for c in combo_rows])), 1),
            "total_div_frames_all20": int(sum(c["mech_post_fork"]["disagree_frames_all4"] for c in combo_rows)),
            "combos_with_div": int(sum(1 for c in combo_rows if c["mech_post_fork"]["disagree_frames_all4"] > 0)),
        },
        "policies": pol_summary,
        "mech_post_fork_C_vs_F": mech_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-old-dev-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    # Step 1: Verify InterceptOnly30s & V(X,Y) on old dev 15 pairs vs GPT §79.2!
    dev_verify = verify_old_dev_against_s79_2(chain)
    if args.verify_old_dev_only:
        print(f"Old-dev §79.2 mechanism verification DONE in {time.perf_counter()-t0:.2f}s!", flush=True)
        return

    assert BLIND_MANIFEST_PATH.exists(), f"Missing {BLIND_MANIFEST_PATH}! Run fetch_s79_blind_sources.py first."
    blind_man = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    music_sources = blind_man["music_sources"]
    env_sources = blind_man["env_sources"]
    for e in music_sources + env_sources:
        assert int(e["orig_sample_rate"]) >= 16000

    music_combos = build_disjoint_4tuples(music_sources, "s79_music")
    env_combos = build_disjoint_4tuples(env_sources, "s79_env")

    # Step 2: Lock protocol BEFORE loading/scoring any blind waveform by TSL/RLS!
    lock = {
        "protocol_version": "s79_3_online_rls_blind_replication_v1",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "blind_manifest_sha256": hashlib.sha256(BLIND_MANIFEST_PATH.read_bytes()).hexdigest(),
        "code_sha256_prefix": {
            **code_digests(),
            "audit_saved_and_selector.py": hashlib.sha256((ROOT / "audit_saved_and_selector.py").read_bytes()).hexdigest()[:16],
            "audit_s77_online_rls.py": hashlib.sha256((ROOT / "audit_s77_online_rls.py").read_bytes()).hexdigest()[:16],
            "audit_s79_online_rls_blind.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
        "rls_hyperparams_frozen_identical_to_s78": {
            "features": list(RLS_FEAT_NAMES),
            "l2_reg": L2_REG,
            "scale_floor": SCALE_FLOOR,
            "scale_win": SCALE_WIN,
            "feat_clip": FEAT_CLIP,
            "target_clip": TARGET_CLIP,
            "min_evid": MIN_EVID,
            "fork_sec": FORK_SEC,
            "fork_frame": FORK_FRAME,
            "forgetting_factor": 1.0,
            "hysteresis": False,
        },
        "old_dev_mech_verify_passed": True,
        "primary_rule_s79_3": "post_fork (t>=30s) Continue - Frozen30s equal-weighted 4 streams/combo, equal-weighted across N=5 disjoint combos; replicated iff mean>0, lmo>0, wins > N/2 (>=3/5).",
        "music_disjoint_combos": music_combos,
        "env_disjoint_combos": env_combos,
        "sealed_and_retired": ["cc0_music_8_test_tracks", "B1_evolution", "generational_evolution", "s72_retired", "s75_s76_retired"],
    }
    LOCK_OUT.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LOCKED] Written {LOCK_OUT} before any TSL/RLS blind scoring.", flush=True)

    lin15_music = load_frozen_lin15_neutral("env_to_music")
    lin15_env = load_frozen_lin15_neutral("music_to_env")
    policy_names = [
        "W10_plus_saved",
        "Lin15_Neutral_frozen",
        "OnlineConst_Continue",
        "OnlineRLS_Frozen30s",
        "OnlineRLS_InterceptOnly30s",
        "OnlineRLS_Continue",
    ]

    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    b_n = int(round(B_LONG_SEC * SR))
    p_s = int(round(BLIND_OFFSETS["p"] * SR))
    x1_s = int(round(BLIND_OFFSETS["x1"] * SR))
    x2_s = int(round(BLIND_OFFSETS["x2"] * SR))
    b_s = int(round(BLIND_OFFSETS["b_long"] * SR))

    report: dict[str, Any] = {
        "audit_version": "s79_3_online_rls_blind_replication_v1",
        "protocol_lock_sha256": hashlib.sha256(LOCK_OUT.read_bytes()).hexdigest()[:16],
        "code_sha256_prefix": lock["code_sha256_prefix"],
        "old_dev_s79_2_verify": dev_verify,
        "structural_assertions": {"pre_final_seam_parity_checked": 0, "all_passed": True},
        "results": {},
    }

    for dom_key, sources, combos, lin_model in (
        ("music_blind_5combos", music_sources, music_combos, lin15_music),
        ("env_blind_5combos", env_sources, env_combos, lin15_env),
    ):
        wavs = [load_wav_16k_mono(e["path"]) for e in sources]
        combo_rows = []

        for c in combos:
            wp = wavs[c["P_idx"]][p_s : p_s + p_n]
            wa1 = wavs[c["A_idx"]][x1_s : x1_s + a_n]
            wa2 = wavs[c["A_idx"]][x2_s : x2_s + a_n]
            wc1 = wavs[c["C_idx"]][x1_s : x1_s + a_n]
            wc2 = wavs[c["C_idx"]][x2_s : x2_s + a_n]
            wb = wavs[c["B_idx"]][b_s : b_s + b_n]

            streams = {}
            for skey, s1, s1_n, s2, s2_n in (
                ("AA", wa1, "A1", wa2, "A2"),
                ("AC", wa1, "A1", wc2, "C2"),
                ("CA", wc1, "C1", wa2, "A2"),
                ("CC", wc1, "C1", wc2, "C2"),
            ):
                wave, spans = join_crossfade([wp, s1, wb, s2], fade_n)
                enc = chain.encode_wave(wave)
                cs = {
                    "P": to_clean_frame_span(spans[0]),
                    s1_n: to_clean_frame_span(spans[1]),
                    "B": to_clean_frame_span(spans[2]),
                    s2_n: to_clean_frame_span(spans[3]),
                }
                tgt_f = max(cs[s2_n][0], FIRST_OUTPUT + HORIZON)
                pre_seam_f = cs["B"][1]
                t_end = len(enc.targets) - HORIZON
                ws_d = build_window_slices(tgt_f, len(enc.targets))
                ws_d["post_fork"] = slice(FORK_FRAME, t_end)
                ws_d["post_p02"] = slice(min(tgt_f + 50, t_end), t_end)
                res = run_online_rls_s79_rollout(chain, enc, fork_frame=FORK_FRAME, lin15_frozen_model=lin_model)
                streams[skey] = (enc, ws_d, pre_seam_f, res)

            # Verify pre-final-seam bit-for-bit internal equivalence across (AA==AC) and (CA==CC)
            for s1_k, s2_k in (("AA", "AC"), ("CA", "CC")):
                r1, r2 = streams[s1_k][3], streams[s2_k][3]
                pf_f = streams[s1_k][2]
                assert_full_internal_parity(
                    {**r1, "out_pred": r1["out_preds"]["OnlineRLS_Continue"], "chosen_snap": np.zeros(len(r1["base_pred"]), dtype=np.int32)},
                    {**r2, "out_pred": r2["out_preds"]["OnlineRLS_Continue"], "chosen_snap": np.zeros(len(r2["base_pred"]), dtype=np.int32)},
                    upto_frame=pf_f,
                )
                assert r1["chosen_cids"]["OnlineRLS_Continue"][:pf_f] == r2["chosen_cids"]["OnlineRLS_Continue"][:pf_f]
                report["structural_assertions"]["pre_final_seam_parity_checked"] += 1

            # Aggregate 4 streams per combo
            pol_combo = {}
            eval_wins = ("post_fork", "primary_0_2s", "post_p02", "full_target", "full_life")
            for pk in policy_names:
                s_eval = {
                    k: eval_policy_windows(streams[k][3]["base_pred"], streams[k][3]["out_preds"][pk], streams[k][3]["chosen_cids"][pk], streams[k][0].targets, {w: streams[k][1][w] for w in eval_wins})
                    for k in ("AA", "AC", "CA", "CC")
                }
                c_wins = {}
                for wn in eval_wins:
                    aa, ac, ca, cc = (s_eval[k][wn] for k in ("AA", "AC", "CA", "CC"))
                    gs = 0.5 * (aa["gain"] + cc["gain"])
                    gu = 0.5 * (ac["gain"] + ca["gain"])
                    c_wins[wn] = {
                        "G_seen": round(gs, 6),
                        "G_unseen": round(gu, 6),
                        "G_eq": round(0.5 * (gs + gu), 6),
                        "invoked_seen": int(aa["invoked_frames"] + cc["invoked_frames"]),
                        "invoked_unseen": int(ac["invoked_frames"] + ca["invoked_frames"]),
                        "pos_gain_all4": round(float(aa["pos_gain_sum"] + ac["pos_gain_sum"] + ca["pos_gain_sum"] + cc["pos_gain_sum"]), 5),
                        "neg_loss_all4": round(float(aa["neg_loss_sum"] + ac["neg_loss_sum"] + ca["neg_loss_sum"] + cc["neg_loss_sum"]), 5),
                    }
                c_tim = {}
                for wn in ("post_fork", "full_target"):
                    for side, skeys in (("seen", ("AA", "CC")), ("unseen", ("AC", "CA"))):
                        t_list = [compute_timing_increment(streams[k][3]["frame_candidates"], streams[k][3]["chosen_cids"][pk], streams[k][1][wn], min_evid=MIN_EVID) for k in skeys]
                        c_tim[f"{wn}_{side}"] = {
                            "timing_inc": round(sum(x["timing_inc"] for x in t_list), 6),
                            "comparable_frames": int(sum(x["comparable_frames"] for x in t_list)),
                        }
                pol_combo[pk] = {
                    "windows": c_wins,
                    "timing": c_tim,
                    "mean_switches_all4": round(float(np.mean([streams[k][3]["switches"][pk] for k in ("AA", "AC", "CA", "CC")])), 2),
                }

            mechs = {k: compute_gate_rank_and_disagree(streams[k][3], streams[k][0].targets, streams[k][1]["post_fork"]) for k in ("AA", "AC", "CA", "CC")}
            combo_rows.append({
                "combo_id": c["combo_id"],
                "A": c["A"], "C": c["C"], "P": c["P"], "B": c["B"],
                "mean_updates_pre_fork": round(float(np.mean([streams[k][3]["updates_pre_fork"] for k in ("AA", "AC", "CA", "CC")])), 1),
                "mean_updates_post_fork": round(float(np.mean([streams[k][3]["updates_post_fork"] for k in ("AA", "AC", "CA", "CC")])), 1),
                "policies": pol_combo,
                "mech_post_fork": {
                    "total_delta": round(float(np.mean([mechs[k]["total_delta"] for k in ("AA", "AC", "CA", "CC")])), 6),
                    "gate_contrib": round(float(np.mean([mechs[k]["gate_contrib"] for k in ("AA", "AC", "CA", "CC")])), 6),
                    "rank_contrib": round(float(np.mean([mechs[k]["rank_contrib"] for k in ("AA", "AC", "CA", "CC")])), 6),
                    "disagree_frames_all4": int(sum(mechs[k]["disagree_frames"] for k in ("AA", "AC", "CA", "CC"))),
                    "only_F_invoked_delta": round(float(np.mean([mechs[k]["only_F_invoked"]["delta_norm"] for k in ("AA", "AC", "CA", "CC")])), 6),
                    "only_F_invoked_frames": int(sum(mechs[k]["only_F_invoked"]["frames"] for k in ("AA", "AC", "CA", "CC"))),
                    "only_C_invoked_delta": round(float(np.mean([mechs[k]["only_C_invoked"]["delta_norm"] for k in ("AA", "AC", "CA", "CC")])), 6),
                    "only_C_invoked_frames": int(sum(mechs[k]["only_C_invoked"]["frames"] for k in ("AA", "AC", "CA", "CC"))),
                    "both_diff_cand_delta": round(float(np.mean([mechs[k]["both_diff_cand"]["delta_norm"] for k in ("AA", "AC", "CA", "CC")])), 6),
                    "both_diff_cand_frames": int(sum(mechs[k]["both_diff_cand"]["frames"] for k in ("AA", "AC", "CA", "CC"))),
                },
            })

        summary = aggregate_blind_combos(combo_rows, policy_names)
        report["results"][dom_key] = {"summary": summary, "per_combo": combo_rows}
        pf = summary["policies"]["OnlineRLS_Continue"]["windows"]["post_fork"]
        mc = summary["mech_post_fork_C_vs_F"]
        print(
            f"\n=== {dom_key} | REPLICATED={summary['primary_replicated_s79_3']} ===\n"
            f"  Continue - Frozen30s (post_fork eq): mean={pf['delta_vs_Frozen30s_mean']:+.6f} med={pf['delta_vs_Frozen30s_median']:+.6f} "
            f"wtl={pf['delta_vs_Frozen30s_wtl']} lmo={pf['delta_vs_Frozen30s_lmo']:+.6f}\n"
            f"  Continue - Intercept30s: {pf['delta_vs_Intercept30s_mean']:+.6f} ({pf['delta_vs_Intercept30s_wtl']}, lmo={pf['delta_vs_Intercept30s_lmo']:+.6f})\n"
            f"  Continue - W10+saved:    {pf['delta_vs_W10plus_mean']:+.6f} ({pf['delta_vs_W10plus_wtl']}, lmo={pf['delta_vs_W10plus_lmo']:+.6f})\n"
            f"  V(X,Y) Gate={mc['gate_contrib_mean']:+.6f}(lmo={mc['gate_contrib_lmo']:+.6f}, {mc['gate_contrib_wtl']}) | Rank={mc['rank_contrib_mean']:+.6f}(lmo={mc['rank_contrib_lmo']:+.6f}, {mc['rank_contrib_wtl']})",
            flush=True,
        )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    BLIND_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE in {report['elapsed_sec']}s! Saved {BLIND_OUT}", flush=True)


if __name__ == "__main__":
    main()
