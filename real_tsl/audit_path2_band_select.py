"""Path 2 Offline Diagnostic (§63.3 #2): Does Stage 5C's 0.2s spectral MSE reduction
translate directly into better real-time spectral band selection on unseen real recordings?

Evaluates strictly causal t -> t+5 band selection on ALL 5 Music dev 60s + ALL 10 DEMAND 60s (x3)
+ full-length recordings, under BOTH:
  (A) Raw de-standardized linear band energy: exp(z * std + mean) - 1e-6
  (B) Train-equalized band energy: raw energy divided by train-only/in-fold per-band mean energy
      (eliminating trivial always-pick-bass shortcut without leaking held-out recordings)
across predetermined 4-band (8 bins/band) and 8-band (4 bins/band) partitions.
"""

import hashlib
import json
from pathlib import Path
import time
import numpy as np

from audit_v1_table1 import DEMAND_60S_STARTS_SEC, slice_wave_60s
from features_v1 import rollout_5c_instrumented
from manifest import build_manifest
from tsl_stream import FIRST_OUTPUT, HORIZON, PlasticityParams, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests


PARTITIONS = (4, 8)  # 4 bands x 8 bins; 8 bands x 4 bins (predetermined)


def spec_z_to_linear_energy(spec_z: np.ndarray, mean32: np.ndarray, std32: np.ndarray) -> np.ndarray:
    """Exact inverse of balanced_frontend._spectrum + Standardizer: exp(z * std + mean) - 1e-6."""
    log_b = spec_z.astype(np.float64) * std32[None, :] + mean32[None, :]
    return np.maximum(np.exp(np.clip(log_b, -20.0, 20.0)) - 1e-6, 0.0)


def group_bands(lin_energy: np.ndarray, n_bands: int) -> np.ndarray:
    """Sum linear energy across equal contiguous frequency bins -> (T, n_bands)."""
    T, D = lin_energy.shape
    assert D == 32 and D % n_bands == 0
    return lin_energy.reshape(T, n_bands, D // n_bands).sum(axis=2)


def eval_band_selection_segment(
    true_bands: np.ndarray,      # (T, B) at each frame (already scaled by band_weights)
    pred_on_bands: np.ndarray,   # (T, B) issued at t for t+H
    pred_off_bands: np.ndarray,  # (T, B) issued at t for t+H
    rms: np.ndarray,
    silence_rms: float,
    fixed_band_idx: int,
) -> dict:
    T = len(true_bands)
    t_idx = np.arange(FIRST_OUTPUT, T - HORIZON, dtype=np.int64)
    fut_idx = t_idx + HORIZON

    y_fut = true_bands[fut_idx]           # (N, B)
    y_cur = true_bands[t_idx]             # (N, B)
    p_on = pred_on_bands[t_idx]           # (N, B)
    p_off = pred_off_bands[t_idx]         # (N, B)

    is_silent = rms[fut_idx] < silence_rms
    is_active = ~is_silent

    def score_mask(mask: np.ndarray) -> dict:
        n = int(np.sum(mask))
        if n == 0:
            return {"n_frames": 0}
        yf = y_fut[mask]
        yc = y_cur[mask]
        po = p_on[mask]
        pf = p_off[mask]

        best_idx = np.argmax(yf, axis=1)
        best_e = yf[np.arange(n), best_idx]
        sum_best = float(np.sum(best_e)) + 1e-12

        choices = {
            "5c_on": np.argmax(po, axis=1),
            "5c_off": np.argmax(pf, axis=1),
            "persist_cur": np.argmax(yc, axis=1),
            "train_fixed": np.full(n, fixed_band_idx, dtype=np.int64),
        }
        res = {"n_frames": n, "mean_oracle_e": round(float(np.mean(best_e)), 6)}
        for name, ch in choices.items():
            got = yf[np.arange(n), ch]
            res[name] = {
                "share": round(float(np.sum(got) / sum_best), 5),
                "regret": round(float(np.mean(best_e - got)), 6),
                "top1_acc": round(float(np.mean(ch == best_idx)), 5),
            }
        res["delta_share_on_minus_off"] = round(res["5c_on"]["share"] - res["5c_off"]["share"], 5)
        res["delta_share_on_minus_persist"] = round(res["5c_on"]["share"] - res["persist_cur"]["share"], 5)
        res["delta_share_on_minus_fixed"] = round(res["5c_on"]["share"] - res["train_fixed"]["share"], 5)
        res["delta_regret_on_minus_off"] = round(res["5c_on"]["regret"] - res["5c_off"]["regret"], 6)
        res["delta_top1_on_minus_off"] = round(res["5c_on"]["top1_acc"] - res["5c_off"]["top1_acc"], 5)
        return res

    return {"active": score_mask(is_active), "silent": score_mask(is_silent)}


def avg_band_evals(evals: list[dict]) -> dict:
    # Average over active dicts (within source first!)
    acts = [e["active"] for e in evals if e["active"]["n_frames"] > 0]
    sils = [e["silent"] for e in evals if e["silent"]["n_frames"] > 0]

    def agg(lst):
        if not lst:
            return {"n_frames": 0}
        out = {
            "n_frames": int(np.sum([x["n_frames"] for x in lst])),
            "mean_oracle_e": round(float(np.mean([x["mean_oracle_e"] for x in lst])), 6),
        }
        for name in ("5c_on", "5c_off", "persist_cur", "train_fixed"):
            out[name] = {
                k: round(float(np.mean([x[name][k] for x in lst])), 5)
                for k in ("share", "regret", "top1_acc")
            }
        for dk in ("delta_share_on_minus_off", "delta_share_on_minus_persist", "delta_share_on_minus_fixed", "delta_regret_on_minus_off", "delta_top1_on_minus_off"):
            out[dk] = round(float(np.mean([x[dk] for x in lst])), 5)
        return out

    return {"active": agg(acts), "silent": agg(sils)}


def run_path2_audit() -> dict:
    t0 = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    mean32 = chain.adapter.normalizer.mean[:32].astype(np.float64)
    std32 = chain.adapter.normalizer.std[:32].astype(np.float64)
    silence_rms = float(chain.gate.silence_rms)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]

    def encode_seg(wave: np.ndarray):
        enc = chain.encode_wave(wave)
        tr_on = rollout_5c_instrumented(chain, enc, PlasticityParams(online=True))
        tr_off = rollout_5c_instrumented(chain, enc, PlasticityParams(online=False))
        return {
            "lin_true": spec_z_to_linear_energy(enc.targets, mean32, std32),
            "lin_on": spec_z_to_linear_energy(tr_on.issued_pred, mean32, std32),
            "lin_off": spec_z_to_linear_energy(tr_off.issued_pred, mean32, std32),
            "rms": enc.rms,
            "mse_off": float(np.mean(tr_off.delivered_mse[tr_off.err_valid])),
            "mse_on": float(np.mean(tr_on.delivered_mse[tr_on.err_valid])),
        }

    print("Encoding Music train/dev (60s) and DEMAND 10 sources (3x60s)...", flush=True)
    m_train = [(f"cc0_{t['track_id']}", [encode_seg(slice_wave_60s(load_wav_16k_mono(t["path"]), 0))])
               for t in tracks if t["split"] == "train" and t["is_ge_60s"]]
    m_dev = [(f"cc0_{t['track_id']}", [encode_seg(slice_wave_60s(load_wav_16k_mono(t["path"]), 0))])
             for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    d_10 = [(f"demand_{d['scene_code'].lower()}",
             [encode_seg(slice_wave_60s(load_wav_16k_mono(d["path"]), st)) for st in DEMAND_60S_STARTS_SEC])
            for d in demand]
    print(f"Encoded in {time.perf_counter() - t0:.1f}s.", flush=True)

    report = {
        "audit_version": "phase0_v1_path2_band_selection",
        "code_sha256_prefix": {
            **code_digests(),
            "audit_path2_band_select.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
        "silence_rms": silence_rms,
        "results": {},
    }

    for n_bands in PARTITIONS:
        for scale_mode in ("raw_linear", "train_equalized"):
            key = f"B{n_bands}_{scale_mode}"

            def eval_domain(train_sources_fn, eval_sources):
                per_src = []
                for idx, (src_name, segs) in enumerate(eval_sources):
                    tr_srcs = train_sources_fn(idx)
                    # Compute train-only per-band mean energy (for train_equalized weights AND fixed band pick!)
                    tr_band_means = []
                    for _, tsegs in tr_srcs:
                        b_list = [group_bands(s["lin_true"][FIRST_OUTPUT + HORIZON:], n_bands).mean(axis=0) for s in tsegs]
                        tr_band_means.append(np.mean(b_list, axis=0))
                    tr_mean_raw = np.mean(tr_band_means, axis=0)  # (B,)
                    band_wt = (1.0 / np.maximum(tr_mean_raw, 1e-12)) if scale_mode == "train_equalized" else np.ones(n_bands)

                    # Pick single best constant band strictly on train sources under this scale_mode!
                    tr_weighted_means = np.mean([m * band_wt for m in tr_band_means], axis=0)
                    fixed_band = int(np.argmax(tr_weighted_means))

                    seg_evals = []
                    for s in segs:
                        bt = group_bands(s["lin_true"], n_bands) * band_wt[None, :]
                        bo = group_bands(s["lin_on"], n_bands) * band_wt[None, :]
                        bf = group_bands(s["lin_off"], n_bands) * band_wt[None, :]
                        seg_evals.append(eval_band_selection_segment(bt, bo, bf, s["rms"], silence_rms, fixed_band))
                    agg_s = avg_band_evals(seg_evals)
                    mse_off = float(np.mean([s["mse_off"] for s in segs]))
                    mse_on = float(np.mean([s["mse_on"] for s in segs]))
                    per_src.append({
                        "source": src_name,
                        "fixed_band_idx": fixed_band,
                        "mse_gain_pct": round(100.0 * (mse_off - mse_on) / max(mse_off, 1e-12), 2),
                        **agg_s,
                    })

                acts = [r["active"] for r in per_src]
                summary = {
                    "n_sources": len(per_src),
                    "5c_on_share": round(float(np.mean([a["5c_on"]["share"] for a in acts])), 5),
                    "5c_off_share": round(float(np.mean([a["5c_off"]["share"] for a in acts])), 5),
                    "persist_share": round(float(np.mean([a["persist_cur"]["share"] for a in acts])), 5),
                    "fixed_share": round(float(np.mean([a["train_fixed"]["share"] for a in acts])), 5),
                    "5c_on_top1": round(float(np.mean([a["5c_on"]["top1_acc"] for a in acts])), 5),
                    "5c_off_top1": round(float(np.mean([a["5c_off"]["top1_acc"] for a in acts])), 5),
                    "persist_top1": round(float(np.mean([a["persist_cur"]["top1_acc"] for a in acts])), 5),
                    "fixed_top1": round(float(np.mean([a["train_fixed"]["top1_acc"] for a in acts])), 5),
                    "delta_share_on_minus_off": round(float(np.mean([a["delta_share_on_minus_off"] for a in acts])), 5),
                    "delta_share_on_minus_persist": round(float(np.mean([a["delta_share_on_minus_persist"] for a in acts])), 5),
                    "delta_share_on_minus_fixed": round(float(np.mean([a["delta_share_on_minus_fixed"] for a in acts])), 5),
                    "delta_top1_on_minus_off": round(float(np.mean([a["delta_top1_on_minus_off"] for a in acts])), 5),
                    "on_beats_off_share": f"{sum(1 for a in acts if a['delta_share_on_minus_off'] > 0)}/{len(acts)}",
                    "on_beats_persist_share": f"{sum(1 for a in acts if a['delta_share_on_minus_persist'] > 0)}/{len(acts)}",
                    "on_beats_fixed_share": f"{sum(1 for a in acts if a['delta_share_on_minus_fixed'] > 0)}/{len(acts)}",
                    "total_silent_frames": int(np.sum([r["silent"]["n_frames"] for r in per_src])),
                }
                return {"per_source": per_src, "summary": summary}

            res_m = eval_domain(lambda _: m_train, m_dev)
            res_d = eval_domain(lambda idx: [d_10[j] for j in range(len(d_10)) if j != idx], d_10)
            report["results"][key] = {"music_dev_60s": res_m, "demand_10_loo_60s": res_d}

            sm, sd = res_m["summary"], res_d["summary"]
            print(
                f"[{key:18s}] Music dev(5): on={sm['5c_on_share']:.4f} off={sm['5c_off_share']:.4f} pers={sm['persist_share']:.4f} fix={sm['fixed_share']:.4f} "
                f"| d(on-off)={sm['delta_share_on_minus_off']:+.4f}({sm['on_beats_off_share']}) d(on-pers)={sm['delta_share_on_minus_persist']:+.4f}({sm['on_beats_persist_share']}) "
                f"top1:{sm['5c_off_top1']:.3f}->{sm['5c_on_top1']:.3f}",
                flush=True,
            )
            print(
                f"[{key:18s}] DEMAND10(LOO): on={sd['5c_on_share']:.4f} off={sd['5c_off_share']:.4f} pers={sd['persist_share']:.4f} fix={sd['fixed_share']:.4f} "
                f"| d(on-off)={sd['delta_share_on_minus_off']:+.4f}({sd['on_beats_off_share']}) d(on-pers)={sd['delta_share_on_minus_persist']:+.4f}({sd['on_beats_persist_share']}) "
                f"top1:{sd['5c_off_top1']:.3f}->{sd['5c_on_top1']:.3f}",
                flush=True,
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    V1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V1_OUT_DIR / "path2_band_selection_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Path 2 audit to {out_path} in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    run_path2_audit()
