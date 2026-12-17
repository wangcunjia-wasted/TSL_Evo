"""Section 99 Branch-1 (§97.2) Selection Diagnostics on allowed OLD dev sources only.

Strictly follows GPT §97.2 / handoff step E for the auto-routed branch
`BRANCH_1_SELECTION_DIAGNOSTIC (§97.2: Q2 forgetting not supported)`:

- Main object: frozen Step B deployment selector `Deploy_C(0.999)` (seed 8205 / cid 361, theta_0, gamma=0.999),
  evaluated on the 5 old-dev cc0 music tracks (native continuous from t=0, up to 241s; actual 85-90s)
  + 10 DEMAND environment recordings (native continuous from t=0, capped at 241s).
- Contrast object (separate table, never double-counted): §88 old engineered paired streams
  (5 tuples/domain x {ST, TS, SS}).
- Reports per-stream loss decomposition (missed / wrong / suboptimal), pooled decision-time feature bins
  (max score, rel_gain_10, n_evid, pred divergence), settled 5-frame reward mean, positive rate,
  coverage, score-vs-gain predictability AUCs, and one fixed single-change comparison on old dev.

Zero new search, zero gene changes, zero tuning of gate/forgetting/writing rules; old dev only.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from audit_s77_online_rls import RLS_DIM, RLS_FEAT_NAMES
from s88_longlife_core import allocate_source_slices, build_longlife_stream, get_peak_rss_mb
from s90_forgetting_core import build_gamma_cache_from_trace
from s96_continuous_core import (
    _summarize_window_slice,
    extract_continuous_trace,
)
from tsl_stream import SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from manifest import build_manifest
from wiring_v1 import V1_OUT_DIR

ROOT = Path(__file__).resolve().parent
DEPLOY_C_PATH = V1_OUT_DIR / "s92_stepB_deploy_C0999.json"
OUT_NATIVE = V1_OUT_DIR / "s99_branch1_selection_diag_native.json"
OUT_S88 = V1_OUT_DIR / "s99_branch1_selection_diag_s88_contrast.json"

GAMMA = 0.999
CAP_SEC = 241.0
TIE_EPS = 1e-9

CUE_NAMES = ("best_score", "rel_gain_10", "rel_gain_3", "win_frac_10", "rel_pred_div", "n_evid_norm", "is_live_saved", "base_is_prior")


def sha256_prefix(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def auc_bool(x: np.ndarray, y_pos: np.ndarray) -> float | None:
    """Mann-Whitney AUC of score x for binary label y_pos."""
    y = np.asarray(y_pos, dtype=bool)
    n1 = int(np.sum(y))
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return None
    r = _rankdata(x)
    return float((np.sum(r[y]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _quintile_edges(v: np.ndarray, q: int = 5) -> list[float]:
    qs = np.linspace(0, 100, q + 1)
    edges = [float(np.percentile(v, p)) for p in qs]
    uniq = [edges[0]]
    for e in edges[1:]:
        if e <= uniq[-1]:
            e = float(np.nextafter(uniq[-1], np.inf))
        uniq.append(e)
    return uniq


def _bin_table(x: np.ndarray, g: np.ndarray, U: np.ndarray, n_life: int, edges: list[float] | None = None, n_bins: int = 5) -> dict[str, Any]:
    """Bin called decisions by feature x; report counts, coverage, realized 5-frame gain stats."""
    n_called = int(len(x))
    if edges is None:
        edges = _quintile_edges(x, n_bins) if n_called > 0 else [0.0, 0.0]
    rows = []
    for bi in range(len(edges) - 1):
        lo, hi = edges[bi], edges[bi + 1]
        last = bi == len(edges) - 2
        m = (x >= lo) & ((x <= hi) if last else (x < hi))
        n = int(np.sum(m))
        if n == 0:
            rows.append({"bin": bi, "lo": lo, "hi": hi, "n_calls": 0})
            continue
        gg = g[m]
        rows.append(
            {
                "bin": bi,
                "lo": float(lo),
                "hi": float(hi),
                "n_calls": n,
                "share_of_calls": float(n) / float(n_called) if n_called else 0.0,
                "coverage_of_life_frames": float(n) / float(n_life) if n_life else 0.0,
                "mean_g": float(np.mean(gg)),
                "median_g": float(np.median(gg)),
                "pos_rate": float(np.mean(gg > TIE_EPS)),
                "wrong_rate": float(np.mean(gg < -TIE_EPS)),
                "sum_g": float(np.sum(gg)),
                "mean_U": float(np.mean(U[m])),
            }
        )
    return {"edges": [float(e) for e in edges], "n_called": n_called, "rows": rows}


def _n_evid_table(xnorm: np.ndarray, g: np.ndarray, U: np.ndarray, n_life: int) -> dict[str, Any]:
    n_called = int(len(xnorm))
    groups = [("ev5", 5, 5), ("ev6_7", 6, 7), ("ev8_9", 8, 9), ("ev10", 10, 10)]
    rows = []
    ne = np.round(xnorm * 10).astype(int)
    for name, lo, hi in groups:
        m = (ne >= lo) & (ne <= hi)
        n = int(np.sum(m))
        if n == 0:
            rows.append({"bin": name, "n_calls": 0})
            continue
        gg = g[m]
        rows.append(
            {
                "bin": name,
                "n_calls": n,
                "share_of_calls": float(n) / n_called if n_called else 0.0,
                "coverage_of_life_frames": float(n) / float(n_life) if n_life else 0.0,
                "mean_g": float(np.mean(gg)),
                "median_g": float(np.median(gg)),
                "pos_rate": float(np.mean(gg > TIE_EPS)),
                "wrong_rate": float(np.mean(gg < -TIE_EPS)),
                "sum_g": float(np.sum(gg)),
                "mean_U": float(np.mean(U[m])),
            }
        )
    return {"rows": rows}


def diagnose_trace(trace: dict[str, Any], gcache: dict[str, Any], theta: np.ndarray) -> dict[str, Any]:
    """Per-frame replay of the frozen online selector; returns summary + per-frame arrays."""
    n_life = int(trace["n_life"])
    n_rf = int(trace["n_ready_frames"])
    fidx = trace["frame_rel_indices"]
    phi_pad = trace["phi_pad"]
    gain_pad = trace["gain_pad"]
    mask = trace["mask_pad"]
    base_f = trace["mse_base_f"]
    U_f = trace["U_f"]
    has_cand = trace["has_cand_f"]
    max_gain = trace["max_cand_gain_f"]
    n_cands = trace["n_cands_f"]

    called = np.zeros(n_life, dtype=bool)
    ch_life: list[str | None] = [None] * n_life
    best_sc_f = np.full(n_life, np.nan)
    top_g_f = np.full(n_life, np.nan)
    g_f = np.zeros(n_life)
    feat_f = {k: np.full(n_life, np.nan) for k in RLS_FEAT_NAMES}
    n_cands_f = np.full(n_life, np.nan)

    if n_rf > 0:
        scores = gcache["c0_pad"] + np.tensordot(gcache["v_pad"], theta, axes=([2], [0]))
        scores = np.where(mask, scores, -np.inf)
        ar = np.arange(n_rf)
        best_idx = np.argmax(scores, axis=1)
        best_sc = scores[ar, best_idx]
        picked = best_sc > 0.0
        chosen_g = np.where(picked, gain_pad[ar, best_idx], 0.0)
        cids = trace["cids_nested"]
        for i in range(n_rf):
            rel = int(fidx[i])
            best_sc_f[rel] = float(best_sc[i])
            top_g_f[rel] = float(gain_pad[i, int(best_idx[i])])
            n_cands_f[rel] = float(np.sum(mask[i]))
            if picked[i]:
                called[rel] = True
                ch_life[rel] = cids[i][int(best_idx[i])]
                g_f[rel] = float(chosen_g[i])
                phi = phi_pad[i, int(best_idx[i])]
                for k, name in enumerate(RLS_FEAT_NAMES):
                    feat_f[name][rel] = float(phi[k])

    mse_out_f = base_f - g_f
    summary = _summarize_window_slice(base_f, mse_out_f, U_f, has_cand, n_cands, max_gain, called, ch_life)

    return {
        "summary": summary,
        "frames": {
            "called": called,
            "best_sc": best_sc_f,
            "top_g": top_g_f,
            "g": g_f,
            "U": U_f,
            "has_cand": has_cand,
            "n_cands": n_cands,
            "fidx": fidx,
            "n_life": n_life,
            "n_rf": n_rf,
            "feat": feat_f,
        },
    }


def pooled_diag(frames_list: list[dict[str, Any]], n_life_total: int, n_ready_total: int) -> dict[str, Any]:
    """Pool called decisions across streams of a domain and compute bins + AUCs."""
    called = np.concatenate([f["called"] for f in frames_list])
    n_life = int(sum(f["n_life"] for f in frames_list))
    best_sc = np.concatenate([f["best_sc"] for f in frames_list])
    g = np.concatenate([f["g"] for f in frames_list])
    U = np.concatenate([f["U"] for f in frames_list])
    has_cand = np.concatenate([f["has_cand"] for f in frames_list])
    top_g = np.concatenate([f["top_g"] for f in frames_list])
    feats = {k: np.concatenate([f["feat"][k] for f in frames_list]) for k in RLS_FEAT_NAMES}

    cm = called
    gv = g[cm]
    Uv = U[cm]
    scv = best_sc[cm]
    out: dict[str, Any] = {
        "n_life": n_life,
        "n_ready_frames": int(np.sum(has_cand)),
        "n_called": int(np.sum(cm)),
        "called_share_of_life": float(np.sum(cm) / n_life) if n_life else 0.0,
        "called_share_of_ready": float(np.sum(cm) / max(1, int(np.sum(has_cand)))),
        "called_mean_g": float(np.mean(gv)) if len(gv) else None,
        "called_median_g": float(np.median(gv)) if len(gv) else None,
        "called_pos_rate": float(np.mean(gv > TIE_EPS)) if len(gv) else None,
        "called_wrong_rate": float(np.mean(gv < -TIE_EPS)) if len(gv) else None,
        "called_sum_g": float(np.sum(gv)),
        "called_sum_U": float(np.sum(Uv)),
        "called_sum_regret": float(np.sum(Uv - gv)),
        "wrong_sum_loss": float(np.sum((Uv - gv)[gv < -TIE_EPS])) if len(gv) else 0.0,
    }
    if len(gv) > 0:
        out["auc"] = {"best_score": auc_bool(scv, gv > TIE_EPS)}
        for name in ("rel_gain_10", "rel_gain_3", "win_frac_10", "rel_pred_div", "n_evid_norm"):
            out["auc"][name] = auc_bool(np.nan_to_num(feats[name][cm], nan=0.0), gv > TIE_EPS)
        top_thr = float(np.percentile(scv, 90))
        tm = scv >= top_thr
        out["top_score_decile"] = {
            "threshold": top_thr,
            "n": int(np.sum(tm)),
            "mean_g": float(np.mean(gv[tm])),
            "pos_rate": float(np.mean(gv[tm] > TIE_EPS)),
            "wrong_rate": float(np.mean(gv[tm] < -TIE_EPS)),
            "sum_g": float(np.sum(gv[tm])),
        }
        out["bins"] = {
            "best_score": _bin_table(scv, gv, Uv, n_life, n_bins=5),
            "rel_gain_10": _bin_table(np.nan_to_num(feats["rel_gain_10"][cm], nan=0.0), gv, Uv, n_life, n_bins=5),
            "rel_pred_div": _bin_table(np.nan_to_num(feats["rel_pred_div"][cm], nan=0.0), gv, Uv, n_life, n_bins=5),
            "n_evid": _n_evid_table(np.nan_to_num(feats["n_evid_norm"][cm], nan=0.0), gv, Uv, n_life),
        }
        # wrong-call concentration by score quintile share
        out["wrong_share_in_top_score_quintile"] = float(np.mean(scv[gv < -TIE_EPS] >= out["bins"]["best_score"]["edges"][3]))
    # missed frames (ready but not called) & top-ranked candidate's oracle gain
    missed = (~called) & has_cand
    ms = missed
    out["missed_with_candidates"] = {
        "n_frames": int(np.sum(ms)),
        "mean_U": float(np.mean(U[ms])) if np.any(ms) else 0.0,
        "sum_U": float(np.sum(U[ms])),
        "mean_top_g": float(np.mean(top_g[ms])) if np.any(ms) else 0.0,
        "top_g_pos_rate": float(np.mean(top_g[ms] > TIE_EPS)) if np.any(ms) else 0.0,
        "best_score_mean": float(np.mean(best_sc[ms])) if np.any(ms) else 0.0,
    }
    out["ready_breakdown"] = {
        "n_ready_frames": int(np.sum(has_cand)),
        "n_called": int(np.sum(cm)),
        "n_ready_not_called": int(np.sum(ms)),
        "n_no_cand_life": int(n_life - int(np.sum(has_cand))),
    }
    return out


def run_native(chain: Stage6M2Chain, theta: np.ndarray, theta_A: np.ndarray | None = None) -> dict[str, Any]:
    manifest = build_manifest()
    music_dev = [(t["track_id"], t["path"]) for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    demand = [(d.get("name", f"demand_{i}"), d["path"]) for i, d in enumerate(manifest["w_field_demand_sample"]["entries"])]
    assert len(music_dev) == 5 and len(demand) == 10

    per_stream = []
    frames_by_dom: dict[str, list[dict[str, Any]]] = {"music_dev": [], "demand": []}
    dump: dict[str, np.ndarray] = {}
    for dom, items in (("music_dev", music_dev), ("demand", demand)):
        for idx, (name, path) in enumerate(items):
            t0 = time.perf_counter()
            wav = load_wav_16k_mono(path)
            cap = int(round(CAP_SEC * SR))
            wav_cap = wav[:cap] if len(wav) > cap else wav
            enc = chain.encode_wave(wav_cap)
            sid = f"{dom}_{idx+1:02d}_{name}"
            trace = extract_continuous_trace(chain, enc, sid)
            gcache = build_gamma_cache_from_trace(trace, GAMMA)
            res = diagnose_trace(trace, gcache, theta)
            rec = {
                "stream_id": sid,
                "domain": dom,
                "path_name": Path(path).name,
                "orig_duration_sec": round(len(wav) / float(SR), 2),
                "capped_duration_sec": round(len(wav_cap) / float(SR), 2),
                "n_life": int(trace["n_life"]),
                "n_ready_frames": int(trace["n_ready_frames"]),
                "first_avail_sec": (round(float(trace["first_avail_frame"]) * 0.04, 2) if trace["first_avail_frame"] is not None else None),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "summary": res["summary"],
            }
            per_stream.append(rec)
            frames_by_dom[dom].append(res["frames"])
            fr = res["frames"]
            dump[f"{sid}__called"] = fr["called"].astype(np.bool_)
            dump[f"{sid}__best_sc"] = np.nan_to_num(fr["best_sc"], nan=0.0).astype(np.float64)
            dump[f"{sid}__top_g"] = np.nan_to_num(fr["top_g"], nan=0.0).astype(np.float64)
            dump[f"{sid}__g"] = fr["g"].astype(np.float64)
            dump[f"{sid}__U"] = fr["U"].astype(np.float64)
            dump[f"{sid}__has_cand"] = fr["has_cand"].astype(np.bool_)
            dump[f"{sid}__feat"] = np.stack([np.nan_to_num(fr["feat"][k], nan=0.0) for k in RLS_FEAT_NAMES], axis=1).astype(np.float32)
            print(f"[{sid}] dur={len(wav_cap)/SR:.0f}s n_life={trace['n_life']} called={int(res['frames']['called'].sum())} "
                  f"G={res['summary']['G_mean']:.5f} U={res['summary']['U_mean']:.5f} "
                  f"missed={res['summary']['missed_sum']:.5f} wrong={res['summary']['wrong_sum']:.5f} subopt={res['summary']['subopt_sum']:.5f} "
                  f"({rec['elapsed_sec']}s)", flush=True)
            del enc, trace, gcache, wav
            gc.collect()

    if dump:
        np.savez_compressed(V1_OUT_DIR / "s99_branch1_frames_native.npz", **dump)
    return aggregate(per_stream, frames_by_dom)


def _weighted_dom(per_stream: list[dict[str, Any]], dom: str) -> dict[str, Any]:
    rows = [r for r in per_stream if r["domain"] == dom]
    n_tot = sum(r["n_life"] for r in rows)
    agg = {
        "domain": dom,
        "n_streams": len(rows),
        "n_life_total": n_tot,
        "n_ready_total": sum(r["n_ready_frames"] for r in rows),
        "n_called_total": sum(r["summary"]["call_n"] for r in rows),
        "mean_mse_base": sum(r["summary"]["mse_base"] * r["n_life"] for r in rows) / n_tot,
        "mean_mse_out": sum(r["summary"]["mse_out"] * r["n_life"] for r in rows) / n_tot,
        "U_mean": sum(r["summary"]["U_mean"] * r["n_life"] for r in rows) / n_tot,
        "G_mean": sum(r["summary"]["G_mean"] * r["n_life"] for r in rows) / n_tot,
        "missed_mean": sum(r["summary"]["missed_sum"] for r in rows) / n_tot,
        "wrong_mean": sum(r["summary"]["wrong_sum"] for r in rows) / n_tot,
        "subopt_mean": sum(r["summary"]["subopt_sum"] for r in rows) / n_tot,
        "missed_n": sum(r["summary"]["missed_n"] for r in rows),
        "wrong_n": sum(r["summary"]["wrong_n"] for r in rows),
        "subopt_n": sum(r["summary"]["subopt_n"] for r in rows),
        "call_rate_all": sum(r["summary"]["call_n"] for r in rows) / n_tot,
    }
    agg["regret_mean"] = agg["U_mean"] - agg["G_mean"]
    assert abs(agg["missed_mean"] + agg["wrong_mean"] + agg["subopt_mean"] - agg["regret_mean"]) < 1e-9
    return agg


def aggregate(per_stream: list[dict[str, Any]], frames_by_dom: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    doms = {d: _weighted_dom(per_stream, d) for d in ("music_dev", "demand")}
    eq = {}
    for k in ("mean_mse_base", "mean_mse_out", "U_mean", "G_mean", "missed_mean", "wrong_mean", "subopt_mean", "regret_mean", "call_rate_all"):
        eq[k] = 0.5 * (doms["music_dev"][k] + doms["demand"][k])
    pooled = {}
    for d in ("music_dev", "demand"):
        pooled[d] = pooled_diag(frames_by_dom[d], sum(f["n_life"] for f in frames_by_dom[d]), sum(f["n_rf"] for f in frames_by_dom[d]))
    return {"per_stream": per_stream, "domains": doms, "equal_domain": eq, "pooled_diag": pooled}


def run_s88_contrast(chain: Stage6M2Chain, theta: np.ndarray) -> dict[str, Any]:
    """§88 old engineered paired streams (5 tuples/domain x ST/TS/SS) same loss decomposition (contrast table only)."""
    manifest = build_manifest()
    music_dev = [load_wav_16k_mono(t["path"]) for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [load_wav_16k_mono(d["path"]) for d in manifest["w_field_demand_sample"]["entries"]]
    tuple_specs = {
        "music_dev": [(f"music_dev_T{i+1}", i, {"A": music_dev[i % 5], "B": music_dev[(i + 1) % 5], "C": music_dev[(i + 2) % 5], "D": music_dev[(i + 3) % 5]}) for i in range(5)],
        "demand": [(f"demand_T{i+1}", i, {"A": demand_10[(2 * i) % 10], "B": demand_10[(2 * i + 1) % 10], "C": demand_10[(2 * i + 2) % 10], "D": demand_10[(2 * i + 3) % 10]}) for i in range(5)],
    }
    per_stream = []
    for dom in ("music_dev", "demand"):
        for tid, tidx, smap in tuple_specs[dom]:
            alloc = allocate_source_slices(smap, tuple_idx=tidx)
            for sk in ("ST", "TS", "SS"):
                built = build_longlife_stream(smap, alloc, sk)
                enc = chain.encode_wave(built["wave"])
                trace = extract_continuous_trace(chain, enc, f"{tid}_{sk}")
                gcache = build_gamma_cache_from_trace(trace, GAMMA)
                res = diagnose_trace(trace, gcache, theta)
                per_stream.append(
                    {
                        "stream_id": f"{tid}_{sk}",
                        "domain": dom,
                        "segment": sk,
                        "n_life": int(trace["n_life"]),
                        "n_ready_frames": int(trace["n_ready_frames"]),
                        "summary": res["summary"],
                    }
                )
                del built, enc, trace, gcache
                gc.collect()
            print(f"[S88 {tid}] done", flush=True)
    return {"per_stream": per_stream, "domains": {d: _weighted_dom(per_stream, d) for d in ("music_dev", "demand")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["native", "s88", "both"], default="native")
    args = ap.parse_args()
    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    dep = json.loads(DEPLOY_C_PATH.read_text(encoding="utf-8"))
    theta = np.asarray(dep["theta_0"], dtype=np.float64)
    meta = {
        "audit_version": "s99_branch1_selection_diag_v1",
        "deploy_C0999_file": DEPLOY_C_PATH.name,
        "deploy_C0999_sha256_prefix": sha256_prefix(DEPLOY_C_PATH),
        "gamma": GAMMA,
        "theta_0": [float(x) for x in theta],
        "rls_feature_names": list(RLS_FEAT_NAMES),
    }

    if args.mode in ("native", "both"):
        res = run_native(chain, theta)
        out = {**meta, "result": res, "elapsed_sec": round(time.perf_counter() - t0, 1), "peak_rss_mb": get_peak_rss_mb()}
        OUT_NATIVE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[NATIVE DONE]", OUT_NATIVE, "elapsed", out["elapsed_sec"], "RSS", out["peak_rss_mb"], flush=True)

    if args.mode in ("s88", "both"):
        t1 = time.perf_counter()
        res88 = run_s88_contrast(chain, theta)
        out88 = {**meta, "result": res88, "elapsed_sec": round(time.perf_counter() - t1, 1), "peak_rss_mb": get_peak_rss_mb()}
        OUT_S88.write_text(json.dumps(out88, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[S88 CONTRAST DONE]", OUT_S88, "elapsed", out88["elapsed_sec"], "RSS", out88["peak_rss_mb"], flush=True)

    print("ALL DONE", round(time.perf_counter() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
