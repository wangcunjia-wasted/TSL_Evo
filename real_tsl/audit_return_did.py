"""Paired Return-Memory Difference-in-Differences Audit (§67.3):
Compare P -> A1 -> B -> A2 (seen A1) vs P -> C -> B -> A2 (unseen C) with:
  - Identical shared birth prefix P (identical frontend gain & frozen M2 prior, verified bit-for-bit)
  - Non-overlapping A1 and A2 from the same recording A with an explicit gap
  - Identical B and A2 waveforms and identical 0.20s smooth crossfade seams
  - Continuous life progression with ZERO host resets, boundaries, or source IDs given to the model
  - Difference-in-Differences (DiD) removing M2 hidden-state carryover:
      DiD = (MSE_off_seen - MSE_on_seen) - (MSE_off_unseen - MSE_on_unseen)
  - Pre-registered primary window: 0-2.0s issued & settled strictly inside pure A2
    (cross-seam in-flight predictions isolated separately), plus first 5f, 2-5s, 5-20s steady, full A2
  - Recent 10-frame causal moving average baseline in the exact same 32-dim standardized MSE metric
  - Auxiliary 8-band selection share relative to mean10 on A2
  - Full mechanism audit (writes, fresh/merge counts, residual delta diff, first A2 write latency,
    and offline diagnostic upper bound of pre-A2 archived snapshots already in DualShadow.snapshots).
"""

import hashlib
import json
from pathlib import Path
import time
import numpy as np

from audit_path2_band_select import group_bands, spec_z_to_linear_energy
from audit_path2_incremental import causal_moving_avg
from features_v1 import InstrumentedShadow
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests


FADE_SEC = 0.20
P_DUR_SEC = 2.0
A_DUR_SEC = 20.0
B_DURS_SEC = (15.0, 5.0)  # Primary predetermined B=15.0s; secondary predetermined short-gap check B=5.0s


def join_crossfade(segments: list[np.ndarray], fade_samples: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Concatenate segments with identical linear crossfades; return (wave, clean_sample_spans).
    clean_sample_spans[i] = (clean_start_sample, clean_end_sample) strictly outside crossfade zones.
    """
    if not segments:
        raise ValueError("Empty segments")
    out = segments[0].astype(np.float32).copy()
    spans = [(0, len(out) - (fade_samples if len(segments) > 1 else 0))]
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)

    for idx in range(1, len(segments)):
        nxt = segments[idx].astype(np.float32)
        if len(out) < fade_samples or len(nxt) < fade_samples:
            raise ValueError("Segment shorter than crossfade")
        join_start = len(out) - fade_samples
        mid = out[-fade_samples:] * (1.0 - ramp) + nxt[:fade_samples] * ramp
        out = np.concatenate([out[:-fade_samples], mid, nxt[fade_samples:]])
        clean_start = join_start + fade_samples
        clean_end = len(out) - (fade_samples if idx + 1 < len(segments) else 0)
        spans.append((clean_start, clean_end))
    return out, spans


def rollout_with_mechanism_audit(chain: Stage6M2Chain, enc, a2_clean_frame: int) -> dict:
    """Run exact original ProgressiveShadow (online ON) + frozen prior (online OFF),
    recording exact mechanism state at a2_clean_frame and archiving all pre-A2 snapshots for offline audit.
    """
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)

    # 1) Frozen OFF rollout
    pred_off = np.zeros((T, 32), dtype=np.float32)
    for t in range(cutoff, T):
        pred_off[t] = (enc.keys[t] @ enc.prior).astype(np.float32)

    # 2) Exact original ProgressiveShadow ON rollout (block_write_idx=None -> bit-for-bit identical to original 5C)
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

    pred_on = np.zeros((T, 32), dtype=np.float32)
    modes = ["unissued"] * T
    pre_a2_state = None

    for t in range(cutoff, T):
        if t == a2_clean_frame:
            # Capture exact mechanism state right as pure A2 begins (before consuming frame a2_clean_frame)
            pre_a2_state = {
                "writes_before_a2": len(model.writes),
                "write_kinds_before_a2": [w.kind for w in model.writes],
                "fresh_before_a2": sum(1 for w in model.writes if w.kind == "fresh"),
                "merge_before_a2": sum(1 for w in model.writes if w.kind == "merge"),
                "regular_before_a2": sum(1 for w in model.writes if w.kind == "regular"),
                "snapshots_before_a2": len(model.snapshots),
                "snapshot_deltas": [s.delta.astype(np.float64).copy() for s in model.snapshots],
                "snapshot_archived_at": [int(s.archived_at) for s in model.snapshots],
                "saved_delta_at_a2": model.saved.delta.astype(np.float64).copy(),
                "saved_count_at_a2": int(model.saved.stats.count),
                "in_trial_at_a2": model.trial is not None,
                "live_preview_at_a2": bool(model.trial is not None and model.trial.live_preview is not None),
            }
        pred_on[t] = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float32)
        modes[t] = str(model.readout)

    # Find first formal write strictly at or after a2_clean_frame
    a2_writes = [w for w in model.writes if w.time >= a2_clean_frame]
    first_a2_write_rel = int(a2_writes[0].time - a2_clean_frame) if a2_writes else None
    first_a2_write_kind = str(a2_writes[0].kind) if a2_writes else None
    first_a2_preview_rel = next((t - a2_clean_frame for t in range(a2_clean_frame, T) if modes[t] == "preview"), None)

    return {
        "pred_off": pred_off,
        "pred_on": pred_on,
        "modes": modes,
        "pre_a2_state": pre_a2_state,
        "first_a2_write_rel": first_a2_write_rel,
        "first_a2_write_kind": first_a2_write_kind,
        "first_a2_preview_rel": first_a2_preview_rel,
        "a2_writes_count": len(a2_writes),
        "total_writes": len(model.writes),
        "total_snapshots": len(model.snapshots),
    }


def frame_mse_issued(pred: np.ndarray, targets: np.ndarray, t_slice: slice) -> float:
    """Exact 5-frame-ahead MSE for predictions ISSUED at t in t_slice, settled at t + HORIZON."""
    t0 = t_slice.start
    t1 = t_slice.stop
    if t1 <= t0:
        return float("nan")
    p = pred[t0:t1].astype(np.float64)
    y = targets[t0 + HORIZON:t1 + HORIZON].astype(np.float64)
    return float(np.mean(np.square(p - y)))


def aux_band_share_vs_m10(
    pred_z: np.ndarray,
    targets_z: np.ndarray,
    mean32: np.ndarray,
    std32: np.ndarray,
    t0: int,
    t1: int,
) -> tuple[float, float]:
    """Auxiliary 8-band raw linear response capture share on [t0, t1) vs 10-frame causal moving average."""
    b_true = group_bands(spec_z_to_linear_energy(targets_z, mean32, std32), 8)
    b_pred = group_bands(spec_z_to_linear_energy(pred_z, mean32, std32), 8)
    b_m10 = causal_moving_avg(b_true, 10)
    yf = b_true[t0 + HORIZON:t1 + HORIZON]
    best_sum = float(np.sum(np.max(yf, axis=1))) + 1e-12
    ch_p = np.argmax(b_pred[t0:t1], axis=1)
    ch_m = np.argmax(b_m10[t0:t1], axis=1)
    sh_p = float(np.sum(yf[np.arange(len(ch_p)), ch_p]) / best_sum)
    sh_m = float(np.sum(yf[np.arange(len(ch_m)), ch_m]) / best_sum)
    return sh_p, sh_m


def run_return_audit() -> dict:
    t0 = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    mean32 = chain.adapter.normalizer.mean[:32].astype(np.float64)
    std32 = chain.adapter.normalizer.std[:32].astype(np.float64)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]

    music_dev = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"]))
                 for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [(f"demand_{d['scene_code'].lower()}", load_wav_16k_mono(d["path"])) for d in demand]

    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))

    report = {
        "audit_version": "phase0_v1_return_did_s67",
        "code_sha256_prefix": {
            **code_digests(),
            "audit_return_did.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
        "protocol": {
            "fade_sec": FADE_SEC,
            "prefix_P_sec": P_DUR_SEC,
            "A1_and_C_and_A2_sec": A_DUR_SEC,
            "B_durs_sec": list(B_DURS_SEC),
            "primary_window": "0-2.0s strictly issued & settled inside pure A2 after B->A2 crossfade",
        },
        "results": {},
    }

    for b_dur in B_DURS_SEC:
        b_n = int(round(b_dur * SR))
        b_key = f"B{int(b_dur)}s"
        report["results"][b_key] = {}

        domain_specs = (
            ("music_dev_5", music_dev, 5 * SR, 50 * SR, 10 * SR),     # A1=[5,25], gap 25s, A2=[50,70]
            ("demand_10", demand_10, 10 * SR, 150 * SR, 10 * SR),     # A1=[10,30], gap 120s, A2=[150,170]
        )

        for dom_name, pool, a1_off, a2_off, bc_off in domain_specs:
            N = len(pool)
            rows = []

            for i in range(N):
                name_a, wav_a = pool[i]
                name_b, wav_b = pool[(i + 1) % N]
                name_c, wav_c = pool[(i + 2) % N]
                name_p, wav_p = pool[(i + 3) % N]

                seg_p = wav_p[0:p_n]
                seg_a1 = wav_a[a1_off:a1_off + a_n]
                seg_a2 = wav_a[a2_off:a2_off + a_n]
                seg_b = wav_b[bc_off:bc_off + b_n]
                seg_c = wav_c[bc_off:bc_off + a_n]

                stream_seen, spans_seen = join_crossfade([seg_p, seg_a1, seg_b, seg_a2], fade_n)
                stream_unseen, spans_unseen = join_crossfade([seg_p, seg_c, seg_b, seg_a2], fade_n)

                # Hard pairing invariants (§67.3 #1)
                assert len(stream_seen) == len(stream_unseen)
                assert spans_seen == spans_unseen
                assert np.array_equal(stream_seen[:spans_seen[0][1]], stream_unseen[:spans_unseen[0][1]])
                b_clean_s = spans_seen[2][0]
                assert np.array_equal(stream_seen[b_clean_s:], stream_unseen[b_clean_s:])

                enc_seen = chain.encode_wave(stream_seen)
                enc_unseen = chain.encode_wave(stream_unseen)
                # Shared prefix P guarantees identical frozen prior & frontend gain
                assert float(np.max(np.abs(enc_seen.prior - enc_unseen.prior))) == 0.0

                # Exact frame index where 64ms frontend window lies strictly inside pure A2 (WIN=1024, HOP=640)
                a2_clean_sample = spans_seen[3][0]
                # Frame t uses samples [(t+1)*HOP - 1024, (t+1)*HOP); require (t+1)*HOP - 1024 >= a2_clean_sample
                a2_clean_f = int(np.ceil((a2_clean_sample + 1024) / float(HOP))) - 1
                a2_clean_f = max(a2_clean_f, FIRST_OUTPUT + HORIZON)
                a2_end_issue = len(enc_seen.targets) - HORIZON  # last frame whose t+5 target lies inside A2

                r_seen = rollout_with_mechanism_audit(chain, enc_seen, a2_clean_f)
                r_unseen = rollout_with_mechanism_audit(chain, enc_unseen, a2_clean_f)

                # Verify recent 10-frame causal moving average baseline in exact 32-dim standardized target space
                m10_seen = causal_moving_avg(enc_seen.targets.astype(np.float64), 10)
                m10_unseen = causal_moving_avg(enc_unseen.targets.astype(np.float64), 10)

                # Define pre-registered evaluation windows on A2 (§67.3 #2)
                win_defs = {
                    "cross_seam": slice(a2_clean_f - HORIZON, a2_clean_f),
                    "first_5f_0_0.2s": slice(a2_clean_f, min(a2_clean_f + 5, a2_end_issue)),
                    "primary_0_2s": slice(a2_clean_f, min(a2_clean_f + 50, a2_end_issue)),
                    "mid_2_5s": slice(min(a2_clean_f + 50, a2_end_issue), min(a2_clean_f + 125, a2_end_issue)),
                    "steady_5_20s": slice(min(a2_clean_f + 125, a2_end_issue), a2_end_issue),
                    "full_A2": slice(a2_clean_f, a2_end_issue),
                }

                win_metrics = {}
                for wname, sl in win_defs.items():
                    mse_off_s = frame_mse_issued(r_seen["pred_off"], enc_seen.targets, sl)
                    mse_on_s = frame_mse_issued(r_seen["pred_on"], enc_seen.targets, sl)
                    mse_off_u = frame_mse_issued(r_unseen["pred_off"], enc_unseen.targets, sl)
                    mse_on_u = frame_mse_issued(r_unseen["pred_on"], enc_unseen.targets, sl)
                    mse_m10 = frame_mse_issued(m10_seen, enc_seen.targets, sl)
                    mse_last = frame_mse_issued(enc_seen.targets, enc_seen.targets, sl)

                    gain_s = mse_off_s - mse_on_s
                    gain_u = mse_off_u - mse_on_u
                    did = gain_s - gain_u  # Positive = seen A1 improved 5C online gain on A2!
                    m2_carry = mse_off_u - mse_off_s  # Positive = M2 GRU itself retained A1 across B!

                    # Offline archived-snapshot diagnostic upper bound (ONLY snapshots archived BEFORE a2_clean_f in seen stream!)
                    snap_best_mse = None
                    snap_best_idx = None
                    snap_last_mse = None
                    snaps = r_seen["pre_a2_state"]["snapshot_deltas"]
                    if snaps:
                        snap_mses = []
                        for delta in snaps:
                            p_snap = (enc_seen.keys @ (enc_seen.prior + delta)).astype(np.float32)
                            snap_mses.append(frame_mse_issued(p_snap, enc_seen.targets, sl))
                        best_k = int(np.argmin(snap_mses))
                        snap_best_mse = round(float(snap_mses[best_k]), 5)
                        snap_best_idx = best_k
                        snap_last_mse = round(float(snap_mses[-1]), 5)

                    win_metrics[wname] = {
                        "n_frames": int(max(0, sl.stop - sl.start)),
                        "mse_off_seen": round(mse_off_s, 5),
                        "mse_on_seen": round(mse_on_s, 5),
                        "mse_off_unseen": round(mse_off_u, 5),
                        "mse_on_unseen": round(mse_on_u, 5),
                        "mse_recent_mean10": round(mse_m10, 5),
                        "mse_persist_last": round(mse_last, 5),
                        "online_gain_seen": round(gain_s, 5),
                        "online_gain_unseen": round(gain_u, 5),
                        "did_return_gain": round(did, 5),
                        "m2_frozen_carryover": round(m2_carry, 5),
                        "diag_best_preA2_snapshot_mse": snap_best_mse,
                        "diag_best_snapshot_idx": snap_best_idx,
                        "diag_last_preA2_snapshot_mse": snap_last_mse,
                        "diag_snap_gain_over_live_on": None if snap_best_mse is None else round(mse_on_s - snap_best_mse, 5),
                    }

                # Auxiliary 8-band share on A2 primary_0_2s & full_A2
                p_sl = win_defs["primary_0_2s"]
                f_sl = win_defs["full_A2"]
                sh_on_s_2s, sh_m10_2s = aux_band_share_vs_m10(r_seen["pred_on"], enc_seen.targets, mean32, std32, p_sl.start, p_sl.stop)
                sh_on_u_2s, _ = aux_band_share_vs_m10(r_unseen["pred_on"], enc_unseen.targets, mean32, std32, p_sl.start, p_sl.stop)
                sh_off_s_2s, _ = aux_band_share_vs_m10(r_seen["pred_off"], enc_seen.targets, mean32, std32, p_sl.start, p_sl.stop)
                sh_off_u_2s, _ = aux_band_share_vs_m10(r_unseen["pred_off"], enc_unseen.targets, mean32, std32, p_sl.start, p_sl.stop)
                band_did_2s = (sh_on_s_2s - sh_off_s_2s) - (sh_on_u_2s - sh_off_u_2s)

                # Residual saved weight difference entering A2
                d_seen_a2 = r_seen["pre_a2_state"]["saved_delta_at_a2"]
                d_unseen_a2 = r_unseen["pre_a2_state"]["saved_delta_at_a2"]
                delta_diff_l2 = float(np.linalg.norm(d_seen_a2 - d_unseen_a2))

                rows.append({
                    "source_A": name_a,
                    "source_B": name_b,
                    "source_C": name_c,
                    "source_P": name_p,
                    "a2_clean_frame": a2_clean_f,
                    "windows": win_metrics,
                    "aux_band_0_2s": {
                        "m10_share": round(sh_m10_2s, 5),
                        "on_seen_share": round(sh_on_s_2s, 5),
                        "on_unseen_share": round(sh_on_u_2s, 5),
                        "did_band_share_pp": round(band_did_2s * 100.0, 3),
                        "on_seen_minus_m10_pp": round((sh_on_s_2s - sh_m10_2s) * 100.0, 3),
                    },
                    "mechanism": {
                        "seen_writes_before_a2": r_seen["pre_a2_state"]["writes_before_a2"],
                        "seen_fresh_merge_reg_before_a2": [
                            r_seen["pre_a2_state"]["fresh_before_a2"],
                            r_seen["pre_a2_state"]["merge_before_a2"],
                            r_seen["pre_a2_state"]["regular_before_a2"],
                        ],
                        "seen_snapshots_before_a2": r_seen["pre_a2_state"]["snapshots_before_a2"],
                        "seen_snapshot_archived_at": r_seen["pre_a2_state"]["snapshot_archived_at"],
                        "unseen_writes_before_a2": r_unseen["pre_a2_state"]["writes_before_a2"],
                        "unseen_snapshots_before_a2": r_unseen["pre_a2_state"]["snapshots_before_a2"],
                        "saved_delta_l2_diff_entering_a2": round(delta_diff_l2, 5),
                        "seen_readout_at_a2_start": r_seen["modes"][a2_clean_f],
                        "unseen_readout_at_a2_start": r_unseen["modes"][a2_clean_f],
                        "seen_first_a2_write_rel_frames": r_seen["first_a2_write_rel"],
                        "unseen_first_a2_write_rel_frames": r_unseen["first_a2_write_rel"],
                        "seen_first_a2_preview_rel_frames": r_seen["first_a2_preview_rel"],
                        "unseen_first_a2_preview_rel_frames": r_unseen["first_a2_preview_rel"],
                    },
                })

            # Aggregate summary across independent sources
            summary = {"n_sources": len(rows), "windows": {}}
            for wname in ("cross_seam", "first_5f_0_0.2s", "primary_0_2s", "mid_2_5s", "steady_5_20s", "full_A2"):
                dids = [r["windows"][wname]["did_return_gain"] for r in rows]
                snaps_g = [r["windows"][wname]["diag_snap_gain_over_live_on"] for r in rows if r["windows"][wname]["diag_snap_gain_over_live_on"] is not None]
                snaps_mse = [r["windows"][wname]["diag_best_preA2_snapshot_mse"] for r in rows if r["windows"][wname]["diag_best_preA2_snapshot_mse"] is not None]
                summary["windows"][wname] = {
                    "mse_off_seen_mean": round(float(np.mean([r["windows"][wname]["mse_off_seen"] for r in rows])), 5),
                    "mse_on_seen_mean": round(float(np.mean([r["windows"][wname]["mse_on_seen"] for r in rows])), 5),
                    "mse_off_unseen_mean": round(float(np.mean([r["windows"][wname]["mse_off_unseen"] for r in rows])), 5),
                    "mse_on_unseen_mean": round(float(np.mean([r["windows"][wname]["mse_on_unseen"] for r in rows])), 5),
                    "mse_recent_mean10_mean": round(float(np.mean([r["windows"][wname]["mse_recent_mean10"] for r in rows])), 5),
                    "did_mean": round(float(np.mean(dids)), 5),
                    "did_median": round(float(np.median(dids)), 5),
                    "did_wins": f"{sum(1 for x in dids if x > 1e-7)}/{len(dids)}",
                    "m2_carryover_mean": round(float(np.mean([r["windows"][wname]["m2_frozen_carryover"] for r in rows])), 5),
                    "n_with_preA2_snapshots": len(snaps_g),
                    "diag_best_snap_mse_mean": round(float(np.mean(snaps_mse)), 5) if snaps_mse else None,
                    "diag_snap_gain_over_live_on_mean": round(float(np.mean(snaps_g)), 5) if snaps_g else None,
                    "diag_snap_wins_over_live_on": f"{sum(1 for x in snaps_g if x > 0)}/{len(snaps_g)}" if snaps_g else "0/0",
                }
            summary["aux_band_0_2s_did_pp_mean"] = round(float(np.mean([r["aux_band_0_2s"]["did_band_share_pp"] for r in rows])), 3)
            summary["mean_preA2_snapshots_seen"] = round(float(np.mean([r["mechanism"]["seen_snapshots_before_a2"] for r in rows])), 2)
            summary["n_residual_delta_diff_gt_0"] = sum(1 for r in rows if r["mechanism"]["saved_delta_l2_diff_entering_a2"] > 1e-6)

            report["results"][b_key][dom_name] = {"per_source": rows, "summary": summary}

            p0 = summary["windows"]["primary_0_2s"]
            print(
                f"[{b_key} {dom_name:11s}] 0-2s MSE: off_s={p0['mse_off_seen_mean']:.4f} on_s={p0['mse_on_seen_mean']:.4f} "
                f"| off_u={p0['mse_off_unseen_mean']:.4f} on_u={p0['mse_on_unseen_mean']:.4f} | m10={p0['mse_recent_mean10_mean']:.4f} "
                f"| DiD={p0['did_mean']:+.5f}(med={p0['did_median']:+.5f},w={p0['did_wins']}) "
                f"| preSnaps={p0['n_with_preA2_snapshots']}/{len(rows)} snapGain={str(p0['diag_snap_gain_over_live_on_mean']):>8s}({p0['diag_snap_wins_over_live_on']})",
                flush=True,
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    V1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V1_OUT_DIR / "return_did_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Return DiD audit to {out_path} in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    run_return_audit()
