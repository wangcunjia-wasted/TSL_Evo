"""Section 88 Step A Old-Dev 10-Seed Engineering Dry-Run (241.0s Mirror-Balanced Long-Life Streams).

Strictly uses ONLY reusable old engineering dev sources:
- 5 cc0_music_16k `dev` tracks (>=85s, ZERO sealed `test` tracks!)
- 10 DEMAND 16k scenes (300s each)
ZERO retired blind sets (§72/§76/§80/§85), ZERO sealed tracks, ZERO `B1`.

Implements ALL §88.1, §88.2, and §88.3 requirements:
- 5 Music dev rotating 4-tuples + 5 DEMAND balanced 4-tuples (10 tuples x {ST, TS, SS} = 30 streams x 241.0s).
- Primary search/eval strictly on ST + TS (50/50 per tuple); SS is strictly diagnostic (excluded from search/primary score).
- Stratified §88.1 cue-conditional environment audit (candidate-weighted AND frame-equal-weighted, stratified by
  rel_gain_10 strength, n_evid, and frame cleanliness clean_interior/cross_seam/fade_zone).
- 10 paired seeds (8201..8210), 400 evals/arm for B, C, D + A, C_frozen, C_zero_q, C_reset_mid.
- Separate zero-shot transfer table for §85 frozen Deploy C (8206/233) and §86 post-hoc B reference (8209/308).
- Full-precision unrounded per-tuple x per-stream x per-seed x per-arm MSE + coverage counts saved to JSON!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from audit_s77_online_rls import RLS_DIM, RLS_FEAT_NAMES
from audit_s82_evo_dryrun import (
    DIR_MUT_STD,
    N_ELITES,
    N_GENS,
    N_OFFSPRING,
    POP_INIT,
    SEEDS,
    TOTAL_BUDGET,
    X_MAX,
    X_MUT_STD,
    normalize_u,
    reflect_interval,
    sample_initial_candidates,
    x_to_r,
)
from manifest import build_manifest
from s88_longlife_core import (
    PHASE1_START_F,
    PHASE2_START_F,
    TAIL_START_F,
    allocate_source_slices,
    build_cached_longlife_stream,
    build_longlife_stream,
    get_peak_rss_mb,
    replay_cached_longlife,
)
from tsl_stream import FIRST_OUTPUT, HOP, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
DEPLOY_S85_PATH = V1_OUT_DIR / "s84_deploy_theta0.json"
FINALISTS_S85_PATH = V1_OUT_DIR / "s84_frozen_30_finalists.json"
OUT_JSON = V1_OUT_DIR / "s88_stepA_longlife_dryrun_audit.json"
OUT_FULL_PRECISION = V1_OUT_DIR / "s88_stepA_full_precision_ledger.json"


def compute_env_cue_audit(cached_tuples: dict[str, list[dict]]) -> dict[str, Any]:
    """Exact §88.1 & §88.2 #4 stratified cue-conditional settled-gain audit on ST & TS (zero selector training!)."""
    out: dict[str, Any] = {}
    for dom in ("music_dev", "demand"):
        t_list = cached_tuples[dom]
        dom_res: dict[str, Any] = {}

        # Compare S phase vs T phase across ST (H1=S, H2=T) and TS (H1=T, H2=S)
        # Collect per-tuple candidate-weighted AND frame-equal-weighted raw_gain & std_gain!
        def summarize_regime(regime_target: str) -> dict[str, Any]:
            # regime_target in ("S", "T")
            categories = (
                "prior_live",
                "prior_snap",
                "all_pos_rg10",
                "clean_interior_prior_live",
                "cross_seam_or_fade_prior_live",
                "rg10_0_to_0p25_prior_live",
                "rg10_0p25_to_1_prior_live",
                "rg10_gt_1_prior_live",
                "evid_5_to_9_prior_live",
                "evid_10_prior_live",
            )
            per_tuple_stats: dict[str, list[dict | None]] = {c: [] for c in categories}

            for tup in t_list:
                acc_cand: dict[str, list[tuple[float, float]]] = {c: [] for c in categories}
                acc_frame: dict[str, list[tuple[float, float]]] = {c: [] for c in categories}

                for sk, ph_wanted in (("ST", "H1" if regime_target == "S" else "H2"),
                                      ("TS", "H2" if regime_target == "S" else "H1")):
                    cs = tup["streams"][sk]
                    ft = cs["frame_tags"]
                    fidx = cs["frame_rel_indices"]
                    phi = cs["phi_pad"]
                    raw_g = cs["gain_pad"]
                    std_g = cs["std_gain_pad"]
                    mask = cs["mask_pad"]

                    for row_i in range(cs["n_ready_frames"]):
                        rel = int(fidx[row_i])
                        if ft["phases"][rel] != ph_wanted:
                            continue
                        cl = ft["cleanliness"][rel]
                        m_row = mask[row_i]
                        p_row = phi[row_i, m_row]
                        rg_row = raw_g[row_i, m_row]
                        sg_row = std_g[row_i, m_row]

                        # Filter positive rel_gain_10 > 0
                        pos_m = p_row[:, 3] > 0.0
                        if not np.any(pos_m):
                            continue
                        p_pos = p_row[pos_m]
                        rg_pos = rg_row[pos_m]
                        sg_pos = sg_row[pos_m]

                        is_live = p_pos[:, 1] > 0.5
                        is_prior = p_pos[:, 2] > 0.5
                        rg10 = p_pos[:, 3]
                        evid = p_pos[:, 7]  # min(n_ev, 10) / 10.0

                        masks_by_cat = {
                            "all_pos_rg10": np.ones(len(p_pos), dtype=bool),
                            "prior_live": is_prior & is_live,
                            "prior_snap": is_prior & (~is_live),
                            "clean_interior_prior_live": (is_prior & is_live) if cl == "clean_interior" else np.zeros(len(p_pos), dtype=bool),
                            "cross_seam_or_fade_prior_live": (is_prior & is_live) if cl != "clean_interior" else np.zeros(len(p_pos), dtype=bool),
                            "rg10_0_to_0p25_prior_live": is_prior & is_live & (rg10 <= 0.25),
                            "rg10_0p25_to_1_prior_live": is_prior & is_live & (rg10 > 0.25) & (rg10 <= 1.0),
                            "rg10_gt_1_prior_live": is_prior & is_live & (rg10 > 1.0),
                            "evid_5_to_9_prior_live": is_prior & is_live & (evid < 0.999),
                            "evid_10_prior_live": is_prior & is_live & (evid >= 0.999),
                        }
                        for cat, cm in masks_by_cat.items():
                            if np.any(cm):
                                r_sel = rg_pos[cm]
                                s_sel = sg_pos[cm]
                                for rv, sv in zip(r_sel, s_sel):
                                    acc_cand[cat].append((float(rv), float(sv)))
                                acc_frame[cat].append((float(np.mean(r_sel)), float(np.mean(s_sel))))

                for cat in categories:
                    if not acc_cand[cat]:
                        per_tuple_stats[cat].append(None)
                    else:
                        rc = np.array([x[0] for x in acc_cand[cat]])
                        sc = np.array([x[1] for x in acc_cand[cat]])
                        rf = np.array([x[0] for x in acc_frame[cat]])
                        sf = np.array([x[1] for x in acc_frame[cat]])
                        per_tuple_stats[cat].append({
                            "n_cand": len(rc),
                            "n_frames": len(rf),
                            "cand_raw_mean": float(np.mean(rc)),
                            "cand_std_mean": float(np.mean(sc)),
                            "frame_raw_mean": float(np.mean(rf)),
                            "frame_std_mean": float(np.mean(sf)),
                        })

            cat_summary = {}
            for cat in categories:
                valid = [x for x in per_tuple_stats[cat] if x is not None]
                cat_summary[cat] = {
                    "covered_tuples": f"{len(valid)}/{len(t_list)}",
                    "total_cand_obs": sum(x["n_cand"] for x in valid),
                    "total_frame_obs": sum(x["n_frames"] for x in valid),
                    "cand_raw_mean": round(float(np.mean([x["cand_raw_mean"] for x in valid])), 6) if valid else None,
                    "cand_std_mean": round(float(np.mean([x["cand_std_mean"] for x in valid])), 4) if valid else None,
                    "frame_raw_mean": round(float(np.mean([x["frame_raw_mean"] for x in valid])), 6) if valid else None,
                    "frame_std_mean": round(float(np.mean([x["frame_std_mean"] for x in valid])), 4) if valid else None,
                    "per_tuple_present": [x is not None for x in per_tuple_stats[cat]],
                    "per_tuple_frame_raw": [round(x["frame_raw_mean"], 6) if x is not None else None for x in per_tuple_stats[cat]],
                    "per_tuple_frame_std": [round(x["frame_std_mean"], 4) if x is not None else None for x in per_tuple_stats[cat]],
                }
            return cat_summary

        s_sum = summarize_regime("S")
        t_sum = summarize_regime("T")

        # Paired common-coverage comparison S vs T per category
        common_cmp = {}
        for cat in s_sum:
            s_r, t_r = s_sum[cat]["per_tuple_frame_raw"], t_sum[cat]["per_tuple_frame_raw"]
            s_s, t_s = s_sum[cat]["per_tuple_frame_std"], t_sum[cat]["per_tuple_frame_std"]
            idxs = [i for i in range(len(t_list)) if s_r[i] is not None and t_r[i] is not None]
            common_cmp[cat] = {
                "common_tuples": f"{len(idxs)}/{len(t_list)}",
                "S_frame_raw_common": round(float(np.mean([s_r[i] for i in idxs])), 6) if idxs else None,
                "T_frame_raw_common": round(float(np.mean([t_r[i] for i in idxs])), 6) if idxs else None,
                "S_frame_std_common": round(float(np.mean([s_s[i] for i in idxs])), 4) if idxs else None,
                "T_frame_std_common": round(float(np.mean([t_s[i] for i in idxs])), 4) if idxs else None,
            }

        dom_res["S_regime"] = s_sum
        dom_res["T_regime"] = t_sum
        dom_res["S_vs_T_common_coverage"] = common_cmp
        out[dom] = dom_res
    return out


def eval_main_st_ts_mse(cached_tuples: dict[str, list[dict]], theta_0: np.ndarray, *, mode: str = "online") -> float:
    """Exact §88.3 primary objective: 50/50 ST & TS inside each tuple -> tuple-equal -> domain-equal. SS EXCLUDED!"""
    def dom_m(t_list: list[dict]) -> float:
        tot = 0.0
        for tup in t_list:
            m_st, _, _ = replay_cached_longlife(tup["streams"]["ST"], theta_0, mode=mode, need_details=False)
            m_ts, _, _ = replay_cached_longlife(tup["streams"]["TS"], theta_0, mode=mode, need_details=False)
            tot += 0.5 * (m_st + m_ts)
        return tot / float(len(t_list))
    return 0.5 * (dom_m(cached_tuples["music_dev"]) + dom_m(cached_tuples["demand"]))


def run_seed_evo(seed: int, cached_tuples: dict[str, list[dict]]) -> dict[str, Any]:
    init_20 = sample_initial_candidates(seed, POP_INIT)

    def eval_init(mode: str, fixed_r1: bool) -> list[dict]:
        rows = []
        for idx, (u, x) in enumerate(init_20):
            r = 1.0 if fixed_r1 else x_to_r(x)
            th = r * u
            obj = eval_main_st_ts_mse(cached_tuples, th, mode=mode)
            rows.append({"cid": idx, "u": u, "x": x, "r": r, "theta": th, "obj": obj})
        return rows

    b_all = eval_init("static", True)
    c_all = eval_init("online", False)
    d_all = [dict(row) for row in c_all]

    def run_es(pool_all: list[dict], mode: str, fixed_r1: bool, rng_seed: int) -> list[dict]:
        rng = np.random.default_rng(rng_seed)
        next_cid = len(pool_all)
        for _ in range(N_GENS):
            elites = sorted(pool_all, key=lambda d: (d["obj"], d["cid"]))[:N_ELITES]
            for el in elites:
                for _ in range(N_OFFSPRING):
                    u_new = normalize_u(el["u"] + DIR_MUT_STD * rng.standard_normal(RLS_DIM))
                    if fixed_r1:
                        x_new, r_new = el["x"], 1.0
                    else:
                        x_new = reflect_interval(el["x"] + X_MUT_STD * float(rng.standard_normal()), 0.0, X_MAX)
                        r_new = x_to_r(x_new)
                    th_new = r_new * u_new
                    obj_new = eval_main_st_ts_mse(cached_tuples, th_new, mode=mode)
                    pool_all.append({"cid": next_cid, "u": u_new, "x": x_new, "r": r_new, "theta": th_new, "obj": obj_new})
                    next_cid += 1
        return pool_all

    b_all = run_es(b_all, "static", True, seed + 10000)
    c_all = run_es(c_all, "online", False, seed + 20000)

    rng_d = np.random.default_rng(seed + 30000)
    for k in range(TOTAL_BUDGET - POP_INIT):
        u = normalize_u(rng_d.standard_normal(RLS_DIM))
        x = float(rng_d.uniform(0.0, X_MAX))
        r = x_to_r(x)
        th = r * u
        obj = eval_main_st_ts_mse(cached_tuples, th, mode="online")
        d_all.append({"cid": POP_INIT + k, "u": u, "x": x, "r": r, "theta": th, "obj": obj})

    def best_of(pool: list[dict]) -> dict:
        w = min(pool, key=lambda d: (d["obj"], d["cid"]))
        return {
            "cid": int(w["cid"]),
            "r": float(w["r"]),
            "x": float(w["x"]),
            "obj": float(w["obj"]),
            "theta": [float(v) for v in w["theta"]],
        }

    def ckpts(pool: list[dict]) -> dict[str, float]:
        return {str(k): float(min(pool[:k], key=lambda d: (d["obj"], d["cid"]))["obj"]) for k in (20, 100, 200, 400)}

    win_B, win_C, win_D = best_of(b_all), best_of(c_all), best_of(d_all)
    return {
        "seed": seed,
        "checkpoints": {"B": ckpts(b_all), "C": ckpts(c_all), "D": ckpts(d_all)},
        "B": win_B,
        "C": win_C,
        "D": win_D,
    }


def extract_stream_windows(cs: dict[str, Any], mse_out_f: np.ndarray, ch_life: list[str | None]) -> dict[str, Any]:
    """Compute full-life, H1, H2 (total, 0..2s, 2..12s, 12..96s), Tail, and S-phase visit_kind windows."""
    ft = cs["frame_tags"]
    n_life = cs["n_life"]
    rst_rel = cs["reset_rel"]   # frame 2425 - 14 = 2411
    tail_rel = cs["tail_rel"]   # frame 4825 - 14 = 4811
    h1_rel = PHASE1_START_F - cs["cutoff"]  # 25 - 14 = 11

    w_h1 = slice(h1_rel, rst_rel)
    w_h2 = slice(rst_rel, tail_rel)
    w_h2_0_2 = slice(rst_rel, min(rst_rel + 50, tail_rel))
    w_h2_2_12 = slice(min(rst_rel + 50, tail_rel), min(rst_rel + 300, tail_rel))
    w_h2_12_96 = slice(min(rst_rel + 300, tail_rel), tail_rel)
    w_tail = slice(tail_rel, n_life)

    # S-phase visit_kind breakdown (clean_interior frames inside S segments ONLY!)
    vk_vals: dict[str, list[float]] = {
        f"{vk}_{sub}": []
        for vk in ("life_first", "phase_first_seen_before", "same_source_return")
        for sub in ("0_2s", "post_2s")
    }
    bks = ft["block_kinds"]
    vks = ft["visit_kinds"]
    cls = ft["cleanliness"]
    srf = ft["seg_rel_frames"]
    for rel in range(n_life):
        if bks[rel] != "S" or cls[rel] != "clean_interior":
            continue
        vk = vks[rel]
        if vk not in ("life_first", "phase_first_seen_before", "same_source_return"):
            continue
        sub = "0_2s" if int(srf[rel]) < 50 else "post_2s"
        vk_vals[f"{vk}_{sub}"].append(float(mse_out_f[rel]))

    sw = sum(1 for i in range(1, n_life) if ch_life[i] != ch_life[i - 1])
    return {
        "full_life": float(np.mean(mse_out_f)),
        "H1": float(np.mean(mse_out_f[w_h1])),
        "H2": float(np.mean(mse_out_f[w_h2])),
        "H2_0_2s": float(np.mean(mse_out_f[w_h2_0_2])),
        "H2_2_12s": float(np.mean(mse_out_f[w_h2_2_12])),
        "H2_12_96s": float(np.mean(mse_out_f[w_h2_12_96])),
        "Tail": float(np.mean(mse_out_f[w_tail])),
        "switches": int(sw),
        "S_visit_kinds": {
            k: {"mean": float(np.mean(v)) if v else None, "n_frames": len(v)}
            for k, v in vk_vals.items()
        },
    }


def summarize_paired_tuples(
    ref_mat: dict[str, list[list[float]]],   # dom -> [tuple_idx][seed_idx]
    cand_mat: dict[str, list[list[float]]],  # dom -> [tuple_idx][seed_idx]
) -> dict[str, Any]:
    """diff = ref - cand (positive = cand lower MSE). Paired by tuple, 10 seeds averaged per tuple, then domain-equal."""
    n_seeds = len(next(iter(cand_mat.values()))[0])
    seed_overall = []
    for si in range(n_seeds):
        dvals = []
        for dom in ("music_dev", "demand"):
            dvals.append(float(np.mean([ref_mat[dom][ti][si] - cand_mat[dom][ti][si] for ti in range(len(cand_mat[dom]))])))
        seed_overall.append(0.5 * (dvals[0] + dvals[1]))

    dom_stats = {}
    all_t = []
    for dom in ("music_dev", "demand"):
        n_t = len(cand_mat[dom])
        tdiffs = []
        for ti in range(n_t):
            td = float(np.mean([ref_mat[dom][ti][si] - cand_mat[dom][ti][si] for si in range(n_seeds)]))
            tdiffs.append(td)
            all_t.append((dom, ti, td))
        mi = int(np.argmax(tdiffs))
        lmo = float(np.mean([v for i, v in enumerate(tdiffs) if i != mi])) if n_t > 1 else tdiffs[0]
        w = sum(1 for v in tdiffs if v > 1e-9)
        t = sum(1 for v in tdiffs if abs(v) <= 1e-9)
        lo = sum(1 for v in tdiffs if v < -1e-9)
        ref_dm = float(np.mean([np.mean(ref_mat[dom][ti]) for ti in range(n_t)]))
        md = float(np.mean(tdiffs))
        dom_stats[dom] = {
            "mean_diff": md,
            "rel_pct": (100.0 * md / ref_dm) if ref_dm > 1e-12 else 0.0,
            "median_diff": float(np.median(tdiffs)),
            "lmo_diff": lmo,
            "worst_tuple_diff": float(min(tdiffs)),
            "wtl": f"{w}/{t}/{lo}",
            "wins": w,
            "per_tuple_diffs": tdiffs,
        }

    overall_mean = 0.5 * (dom_stats["music_dev"]["mean_diff"] + dom_stats["demand"]["mean_diff"])
    best_dom, best_ti, best_val = max(all_t, key=lambda x: x[2])
    if best_val > 0.0:
        rw = [float(np.mean([v for d, ti, v in all_t if d == dom and not (d == best_dom and ti == best_ti)])) for dom in ("music_dev", "demand")]
        lmo_overall = 0.5 * (rw[0] + rw[1])
    else:
        lmo_overall = overall_mean

    return {
        "overall_mean_diff": overall_mean,
        "overall_lmo_reweighted_diff": lmo_overall,
        "dropped_max_tuple": f"{best_dom}_T{best_ti+1} ({best_val:+.6f})",
        "total_wins_of_10": dom_stats["music_dev"]["wins"] + dom_stats["demand"]["wins"],
        "pos_seeds_of_10": sum(1 for v in seed_overall if v > 1e-9),
        "seed_overall_mean": float(np.mean(seed_overall)),
        "seed_overall_pop_std": float(np.std(seed_overall, ddof=0)),
        "seed_overall_median": float(np.median(seed_overall)),
        "per_seed_overall_diffs": seed_overall,
        "domains": dom_stats,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    manifest = build_manifest()

    music_dev = [load_wav_16k_mono(t["path"]) for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [load_wav_16k_mono(d["path"]) for d in manifest["w_field_demand_sample"]["entries"]]
    assert len(music_dev) == 5 and len(demand_10) == 10

    tuple_specs = {
        "music_dev": [
            (f"music_dev_T{i+1}", i, {"A": music_dev[i % 5], "B": music_dev[(i + 1) % 5], "C": music_dev[(i + 2) % 5], "D": music_dev[(i + 3) % 5]})
            for i in range(5)
        ],
        "demand": [
            (f"demand_T{i+1}", i, {"A": demand_10[(2 * i) % 10], "B": demand_10[(2 * i + 1) % 10], "C": demand_10[(2 * i + 2) % 10], "D": demand_10[(2 * i + 3) % 10]})
            for i in range(5)
        ],
    }

    # 1) Build & cache all 30 streams (10 tuples x {ST, TS, SS}) with full parity assertions!
    t_c0 = time.perf_counter()
    cached_tuples: dict[str, list[dict]] = {"music_dev": [], "demand": []}
    snaps_all, cache_secs_all = [], []
    for dom in ("music_dev", "demand"):
        for tid, tidx, smap in tuple_specs[dom]:
            alloc = allocate_source_slices(smap, tuple_idx=tidx)
            built = {k: build_longlife_stream(smap, alloc, k) for k in ("ST", "TS", "SS")}
            encs = {k: chain.encode_wave(built[k]["wave"]) for k in ("ST", "TS", "SS")}
            # Verify prior & tail target parity on EVERY tuple!
            assert float(np.max(np.abs(encs["ST"].prior - encs["TS"].prior))) == 0.0
            assert float(np.max(np.abs(encs["ST"].prior - encs["SS"].prior))) == 0.0
            tf = max(built[k]["tail_clean_frame"] for k in ("ST", "TS", "SS"))
            assert float(np.max(np.abs(encs["ST"].targets[tf:] - encs["TS"].targets[tf:]))) == 0.0
            assert float(np.max(np.abs(encs["ST"].targets[tf:] - encs["SS"].targets[tf:]))) == 0.0

            streams_c = {}
            for sk in ("ST", "TS", "SS"):
                cs = build_cached_longlife_stream(chain, encs[sk], f"{tid}_{sk}", built[sk]["seg_meta"], t_reset=PHASE2_START_F)
                streams_c[sk] = cs
                snaps_all.append(cs["n_snaps_end"])
                cache_secs_all.append(cs["cache_sec"])
            cached_tuples[dom].append({"tuple_id": tid, "streams": streams_c})
            print(
                f"[CACHED {tid}] snaps(ST/TS/SS)={streams_c['ST']['n_snaps_end']}/{streams_c['TS']['n_snaps_end']}/{streams_c['SS']['n_snaps_end']} "
                f"cache_sec={streams_c['ST']['cache_sec']:.1f}/{streams_c['TS']['cache_sec']:.1f}/{streams_c['SS']['cache_sec']:.1f}",
                flush=True,
            )
    total_cache_sec = round(time.perf_counter() - t_c0, 2)
    print(f"[CACHE DONE] 30 x 241s streams cached in {total_cache_sec}s (peak RSS {get_peak_rss_mb()} MB).", flush=True)

    # 2) Stratified §88.1 environment cue audit (zero selector optimization)
    env_cue_audit = compute_env_cue_audit(cached_tuples)

    # 3) Run 10 paired seeds x 400 evals on ST + TS ONLY (SS strictly excluded!)
    t_e0 = time.perf_counter()
    seed_results = []
    for sd in SEEDS:
        sr = run_seed_evo(sd, cached_tuples)
        seed_results.append(sr)
        print(
            f"  [seed {sd}] ST+TS obj: B={sr['B']['obj']:.6f} | C={sr['C']['obj']:.6f} (r={sr['C']['r']:.3f}) "
            f"| D={sr['D']['obj']:.6f} (r={sr['D']['r']:.3f}) | B-C={sr['B']['obj']-sr['C']['obj']:+.6f}",
            flush=True,
        )
    evo_sec = round(time.perf_counter() - t_e0, 2)
    print(f"[EVO DONE] 10 seeds x 3 arms x 400 evals in {evo_sec}s.", flush=True)

    # 4) Load §85 transfer vectors (frozen Deploy C = 8206/233; §86 post-hoc B ref = 8209/308)
    dep85 = json.loads(DEPLOY_S85_PATH.read_text(encoding="utf-8"))
    fin85 = json.loads(FINALISTS_S85_PATH.read_text(encoding="utf-8"))["seed_finalists"]
    s85_deploy_C_th = np.asarray(dep85["theta_0"], dtype=np.float64)
    s85_posthoc_B_rec = [r["B"] for r in fin85 if int(r["seed"]) == 8209][0]
    assert int(s85_posthoc_B_rec["cid"]) == 308
    s85_posthoc_B_th = np.asarray(s85_posthoc_B_rec["theta"], dtype=np.float64)

    # 5) Full-precision evaluation across ALL arms, ALL 30 streams, ALL 10 seeds!
    zero_th = np.zeros(RLS_DIM, dtype=np.float64)
    arm_names = ("base", "W10_plus_saved", "A", "B", "C", "D", "C_frozen", "C_zero_q", "C_reset_mid")
    # full_ledger[arm][dom][ti][sk][si] = window_dict
    full_ledger: dict[str, dict[str, list[dict[str, list[dict]]]]] = {
        a: {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music_dev", "demand")}
        for a in arm_names
    }
    div_rates = {k: {"ST": [], "TS": [], "SS": []} for k in ("C_vs_zero_q", "C_vs_frozen", "C_vs_reset_mid_H2plus")}

    for dom in ("music_dev", "demand"):
        for ti, tup in enumerate(cached_tuples[dom]):
            for sk in ("ST", "TS", "SS"):
                cs = tup["streams"][sk]
                base_w = extract_stream_windows(cs, cs["mse_base_f"], [None] * cs["n_life"])
                w10_w = extract_stream_windows(cs, cs["mse_w10_f"], [None] * cs["n_life"])
                _, af, ach = replay_cached_longlife(cs, zero_th, mode="online", need_details=True)
                a_w = extract_stream_windows(cs, af, ach)

                for si, sr in enumerate(seed_results):
                    full_ledger["base"][dom][ti][sk].append(base_w)
                    full_ledger["W10_plus_saved"][dom][ti][sk].append(w10_w)
                    full_ledger["A"][dom][ti][sk].append(a_w)

                    thB = np.asarray(sr["B"]["theta"], dtype=np.float64)
                    thC = np.asarray(sr["C"]["theta"], dtype=np.float64)
                    thD = np.asarray(sr["D"]["theta"], dtype=np.float64)

                    _, bf, bch = replay_cached_longlife(cs, thB, mode="static", need_details=True)
                    _, cf, cch = replay_cached_longlife(cs, thC, mode="online", need_details=True)
                    _, df, dch = replay_cached_longlife(cs, thD, mode="online", need_details=True)
                    _, ff, fch = replay_cached_longlife(cs, thC, mode="static", need_details=True)
                    _, qf, qch = replay_cached_longlife(cs, thC, mode="zero_q", need_details=True)
                    _, rf, rch = replay_cached_longlife(cs, thC, mode="reset_mid", need_details=True)

                    full_ledger["B"][dom][ti][sk].append(extract_stream_windows(cs, bf, bch))
                    full_ledger["C"][dom][ti][sk].append(extract_stream_windows(cs, cf, cch))
                    full_ledger["D"][dom][ti][sk].append(extract_stream_windows(cs, df, dch))
                    full_ledger["C_frozen"][dom][ti][sk].append(extract_stream_windows(cs, ff, fch))
                    full_ledger["C_zero_q"][dom][ti][sk].append(extract_stream_windows(cs, qf, qch))
                    full_ledger["C_reset_mid"][dom][ti][sk].append(extract_stream_windows(cs, rf, rch))

                    # Divergence rates over ready frames
                    fidx = cs["frame_rel_indices"]
                    rst_rel = cs["reset_rel"]
                    div_rates["C_vs_zero_q"][sk].append(float(np.mean([cch[int(i)] != qch[int(i)] for i in fidx])))
                    div_rates["C_vs_frozen"][sk].append(float(np.mean([cch[int(i)] != fch[int(i)] for i in fidx])))
                    fidx_h2 = [int(i) for i in fidx if int(i) >= rst_rel]
                    if fidx_h2:
                        div_rates["C_vs_reset_mid_H2plus"][sk].append(float(np.mean([cch[i] != rch[i] for i in fidx_h2])))

    # Evaluate §85 Direct Transfer (separate table!)
    transfer_arms = {
        "S85_PostHocB_8209_308": (s85_posthoc_B_th, "static"),
        "S85_DeployC_8206_233_online": (s85_deploy_C_th, "online"),
        "S85_DeployC_8206_233_zero_q": (s85_deploy_C_th, "zero_q"),
        "S85_DeployC_8206_233_reset_mid": (s85_deploy_C_th, "reset_mid"),
        "S85_DeployC_8206_233_frozen": (s85_deploy_C_th, "static"),
    }
    transfer_ledger: dict[str, dict[str, list[dict[str, dict]]]] = {
        ta: {dom: [{} for _ in range(5)] for dom in ("music_dev", "demand")}
        for ta in transfer_arms
    }
    for ta, (th, md) in transfer_arms.items():
        for dom in ("music_dev", "demand"):
            for ti, tup in enumerate(cached_tuples[dom]):
                for sk in ("ST", "TS", "SS"):
                    cs = tup["streams"][sk]
                    _, mf, ch = replay_cached_longlife(cs, th, mode=md, need_details=True)
                    transfer_ledger[ta][dom][ti][sk] = extract_stream_windows(cs, mf, ch)

    # Helper to build [dom][ti][si] matrix for ST+TS average or a specific stream_kind & window
    def extract_mat(arm: str, streams: tuple[str, ...] = ("ST", "TS"), field: str = "full_life") -> dict[str, list[list[float]]]:
        return {
            dom: [
                [
                    float(np.mean([full_ledger[arm][dom][ti][sk][si][field] for sk in streams]))
                    for si in range(len(SEEDS))
                ]
                for ti in range(5)
            ]
            for dom in ("music_dev", "demand")
        }

    # Main paired comparisons (ST+TS 50/50 per tuple!)
    paired_main = {
        "PRIMARY_B_minus_C": summarize_paired_tuples(extract_mat("B"), extract_mat("C")),
        "A_minus_C": summarize_paired_tuples(extract_mat("A"), extract_mat("C")),
        "D_minus_C": summarize_paired_tuples(extract_mat("D"), extract_mat("C")),
        "Cfrozen_minus_C": summarize_paired_tuples(extract_mat("C_frozen"), extract_mat("C")),
        "Czeroq_minus_C": summarize_paired_tuples(extract_mat("C_zero_q"), extract_mat("C")),
        "W10plus_minus_C": summarize_paired_tuples(extract_mat("W10_plus_saved"), extract_mat("C")),
        "Base_minus_C": summarize_paired_tuples(extract_mat("base"), extract_mat("C")),
        "Base_minus_B": summarize_paired_tuples(extract_mat("base"), extract_mat("B")),
    }

    # Reset diagnostics: C_reset_mid - full C (positive = keeping history helps!) on SS, ST, TS across windows
    reset_diag = {}
    for sk in ("SS", "ST", "TS"):
        reset_diag[sk] = {}
        for wk in ("full_life", "H2", "H2_0_2s", "H2_2_12s", "H2_12_96s", "Tail"):
            reset_diag[sk][wk] = summarize_paired_tuples(
                extract_mat("C_reset_mid", streams=(sk,), field=wk),
                extract_mat("C", streams=(sk,), field=wk),
            )

    # Paired SS vs ST Phase-2 reset benefit: (reset_benefit_SS) - (reset_benefit_ST)
    # Positive means keeping history helps MORE in SS than in ST (exact §88.3 trigger check!)
    ss_h2_ben = {
        dom: [[full_ledger["C_reset_mid"][dom][ti]["SS"][si]["H2"] - full_ledger["C"][dom][ti]["SS"][si]["H2"] for si in range(len(SEEDS))] for ti in range(5)]
        for dom in ("music_dev", "demand")
    }
    st_h2_ben = {
        dom: [[full_ledger["C_reset_mid"][dom][ti]["ST"][si]["H2"] - full_ledger["C"][dom][ti]["ST"][si]["H2"] for si in range(len(SEEDS))] for ti in range(5)]
        for dom in ("music_dev", "demand")
    }
    reset_ss_minus_st_H2 = summarize_paired_tuples(ss_h2_ben, st_h2_ben)

    # Overall arm summaries on ST+TS
    arm_summaries = {}
    for arm in arm_names:
        mat = extract_mat(arm, ("ST", "TS"), "full_life")
        sm = [float(np.mean([mat["music_dev"][ti][si] for ti in range(5)])) for si in range(len(SEEDS))]
        sd = [float(np.mean([mat["demand"][ti][si] for ti in range(5)])) for si in range(len(SEEDS))]
        seq = [0.5 * (a + b) for a, b in zip(sm, sd)]
        sw_m = float(np.mean([[[full_ledger[arm]["music_dev"][ti][sk][si]["switches"] for si in range(len(SEEDS))] for sk in ("ST", "TS")] for ti in range(5)]))
        sw_d = float(np.mean([[[full_ledger[arm]["demand"][ti][sk][si]["switches"] for si in range(len(SEEDS))] for sk in ("ST", "TS")] for ti in range(5)]))
        arm_summaries[arm] = {
            "music_mean": float(np.mean(sm)),
            "demand_mean": float(np.mean(sd)),
            "equal_domain_mean": float(np.mean(seq)),
            "equal_domain_pop_std": float(np.std(seq, ddof=0)),
            "equal_domain_median": float(np.median(seq)),
            "per_seed_equal_domain": seq,
            "mean_switches_music": round(sw_m, 2),
            "mean_switches_demand": round(sw_d, 2),
        }

    # Transfer summary table (ST+TS 50/50 + SS H2 reset diagnostic)
    transfer_summary = {}
    for ta in transfer_arms:
        mm = float(np.mean([0.5 * (transfer_ledger[ta]["music_dev"][ti]["ST"]["full_life"] + transfer_ledger[ta]["music_dev"][ti]["TS"]["full_life"]) for ti in range(5)]))
        dm = float(np.mean([0.5 * (transfer_ledger[ta]["demand"][ti]["ST"]["full_life"] + transfer_ledger[ta]["demand"][ti]["TS"]["full_life"]) for ti in range(5)]))
        transfer_summary[ta] = {
            "music_mean": mm,
            "demand_mean": dm,
            "equal_domain_mean": 0.5 * (mm + dm),
            "H2_SS_eq": 0.5 * (
                float(np.mean([transfer_ledger[ta]["music_dev"][ti]["SS"]["H2"] for ti in range(5)]))
                + float(np.mean([transfer_ledger[ta]["demand"][ti]["SS"]["H2"] for ti in range(5)]))
            ),
            "H2_ST_eq": 0.5 * (
                float(np.mean([transfer_ledger[ta]["music_dev"][ti]["ST"]["H2"] for ti in range(5)]))
                + float(np.mean([transfer_ledger[ta]["demand"][ti]["ST"]["H2"] for ti in range(5)]))
            ),
            "H2_TS_eq": 0.5 * (
                float(np.mean([transfer_ledger[ta]["music_dev"][ti]["TS"]["H2"] for ti in range(5)]))
                + float(np.mean([transfer_ledger[ta]["demand"][ti]["TS"]["H2"] for ti in range(5)]))
            ),
        }

    # S-phase visit_kind breakdown for A, B, C (separate ST_H1 vs TS_H2 so life_first vs phase_first_seen_before are crystal clear!)
    visit_kind_summary = {}
    for dom in ("music_dev", "demand"):
        visit_kind_summary[dom] = {}
        for sk in ("ST", "TS"):
            visit_kind_summary[dom][sk] = {}
            for vk_key in (
                "life_first_0_2s", "life_first_post_2s",
                "phase_first_seen_before_0_2s", "phase_first_seen_before_post_2s",
                "same_source_return_0_2s", "same_source_return_post_2s",
            ):
                n_frames_tot = sum(full_ledger["A"][dom][ti][sk][0]["S_visit_kinds"][vk_key]["n_frames"] for ti in range(5))
                if n_frames_tot == 0:
                    continue
                row = {"total_clean_frames": int(n_frames_tot)}
                for arm in ("base", "A", "B", "C"):
                    vals = [
                        float(np.mean([full_ledger[arm][dom][ti][sk][si]["S_visit_kinds"][vk_key]["mean"] for si in range(len(SEEDS))]))
                        for ti in range(5)
                        if full_ledger[arm][dom][ti][sk][0]["S_visit_kinds"][vk_key]["mean"] is not None
                    ]
                    row[arm] = float(np.mean(vals)) if vals else None
                row["B_minus_C"] = (row["B"] - row["C"]) if (row["B"] is not None and row["C"] is not None) else None
                visit_kind_summary[dom][sk][vk_key] = row

    # Phase-by-phase breakdown (H1, H2, Tail) for ST, TS, SS across B, C, C_zero_q, C_reset_mid
    phase_breakdown = {}
    for sk in ("ST", "TS", "SS"):
        phase_breakdown[sk] = {}
        for ph in ("full_life", "H1", "H2", "H2_0_2s", "H2_2_12s", "H2_12_96s", "Tail"):
            phase_breakdown[sk][ph] = {}
            for arm in ("base", "A", "B", "C", "C_frozen", "C_zero_q", "C_reset_mid"):
                mat = extract_mat(arm, (sk,), ph)
                mm = float(np.mean(mat["music_dev"]))
                dm = float(np.mean(mat["demand"]))
                phase_breakdown[sk][ph][arm] = {"music": mm, "demand": dm, "eq": 0.5 * (mm + dm)}

    code_hashes = {
        **code_digests(),
        "s88_longlife_core.py": hashlib.sha256((ROOT / "s88_longlife_core.py").read_bytes()).hexdigest()[:16],
        "audit_s88_stepA_dryrun.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "verify_s88_unit_acceptance.py": hashlib.sha256((ROOT / "verify_s88_unit_acceptance.py").read_bytes()).hexdigest()[:16],
    }

    report = {
        "audit_version": "s88_stepA_old_dev_longlife_241s_v1",
        "disclaimer": "OLD ENGINEERING DEV SET ONLY (5 cc0_music dev + 10 DEMAND, overlapping tuples). NOT out-of-sample blind!",
        "code_sha256_prefix": code_hashes,
        "runtime_and_resources": {
            "n_streams_cached": 30,
            "audio_minutes_total": round(30 * 241.0 / 60.0, 2),
            "total_cache_sec": total_cache_sec,
            "cache_sec_per_audio_min": round(total_cache_sec / (30 * 241.0 / 60.0), 2),
            "evo_10seeds_sec": evo_sec,
            "snaps_min_med_max": [int(min(snaps_all)), float(np.median(snaps_all)), int(max(snaps_all))],
            "peak_rss_mb": get_peak_rss_mb(),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "env_cue_audit_s88_1": env_cue_audit,
        "seed_finalists": seed_results,
        "c_radii_10seeds": [round(sr["C"]["r"], 4) for sr in seed_results],
        "d_radii_10seeds": [round(sr["D"]["r"], 4) for sr in seed_results],
        "train_checkpoints_10seed_mean": {
            ak: {str(k): float(np.mean([sr["checkpoints"][ak][str(k)] for sr in seed_results])) for k in (20, 100, 200, 400)}
            for ak in ("B", "C", "D")
        },
        "arm_summaries_ST_TS": arm_summaries,
        "paired_comparisons_ST_TS": paired_main,
        "divergence_rates_mean": {k: {sk: round(float(np.mean(v)), 4) for sk, v in d.items()} for k, d in div_rates.items()},
        "reset_diagnostics_Creset_minus_C": reset_diag,
        "reset_paired_SS_minus_ST_H2": reset_ss_minus_st_H2,
        "phase_breakdown": phase_breakdown,
        "S_visit_kind_breakdown": visit_kind_summary,
        "s85_direct_transfer_separate": transfer_summary,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_FULL_PRECISION.write_text(json.dumps({
        "full_precision_ledger": full_ledger,
        "s85_transfer_ledger": transfer_ledger,
    }, ensure_ascii=False), encoding="utf-8")

    pm = paired_main["PRIMARY_B_minus_C"]
    zq = paired_main["Czeroq_minus_C"]
    rss_ss = reset_diag["SS"]["H2"]
    rss_st = reset_diag["ST"]["H2"]
    rss_ts = reset_diag["TS"]["H2"]
    print(
        f"\n================ STEP A OLD-DEV SUMMARY (241s LONG-LIFE) ================\n"
        f"PRIMARY B - C (ST+TS): overall={pm['overall_mean_diff']:+.6f} | LMO={pm['overall_lmo_reweighted_diff']:+.6f} "
        f"| wins={pm['total_wins_of_10']}/10 | pos_seeds={pm['pos_seeds_of_10']}/10\n"
        f"  Music: {pm['domains']['music_dev']['mean_diff']:+.6f} ({pm['domains']['music_dev']['wtl']}) "
        f"| Demand: {pm['domains']['demand']['mean_diff']:+.6f} ({pm['domains']['demand']['wtl']})\n"
        f"C_zero_q - C (reward feedback value): overall={zq['overall_mean_diff']:+.6f} ({zq['total_wins_of_10']}/10, {zq['pos_seeds_of_10']}/10 seeds)\n"
        f"RESET H2 (C_reset - C, + means keep history helps): SS={rss_ss['overall_mean_diff']:+.6f} ({rss_ss['total_wins_of_10']}/10) "
        f"| ST={rss_st['overall_mean_diff']:+.6f} ({rss_st['total_wins_of_10']}/10) | TS={rss_ts['overall_mean_diff']:+.6f} ({rss_ts['total_wins_of_10']}/10)\n"
        f"DONE in {report['runtime_and_resources']['total_elapsed_sec']}s (peak RSS {report['runtime_and_resources']['peak_rss_mb']} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
