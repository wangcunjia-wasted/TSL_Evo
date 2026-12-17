"""Section 90 Fixed-Gamma Prior-Anchored Forgetting Ablation (Old Engineering Dev Set Only).

Strictly follows §90.2 & §90.3:
- Leaves §88 code & artifacts completely intact; saves new code & ledgers separately.
- Uses ONLY reusable old dev sources (5 cc0_music dev + 10 DEMAND -> 10 tuples x {ST, TS, SS} = 30 x 241s streams).
- ZERO sealed tracks, ZERO retired blind sets, ZERO B1, ZERO Step B launch.

Two strictly separated stages:
- STEP 1 (Frozen §89 C vectors, NO re-evolution):
    Sweeps all 6 fixed gamma levels (1.0, 0.9997, 0.999, 0.998, 0.995, 0.99) sequentially, freeing per-gamma
    caches after each level. Compares C(1) - C(gamma) paired per seed & tuple, plus B - C(gamma),
    ST/TS Phase-2 & Tail windows, SS DEMAND cost, and prior-dominance diagnostics.
- STEP 2 (10-Seed Re-Evolution at Step-1 Best Non-1 gamma*):
    Picks best non-1 gamma* by Step-1 ST+TS equal-domain mean (tie-break: larger gamma), then re-evolves
    C_reopt(gamma*) and D_reopt(gamma*) using exact same 10 seeds (8201..8210), same initial populations,
    and 400 evals/arm on ST+TS (SS strictly excluded from search!), comparing against C(1.0) and B.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from audit_s77_online_rls import RLS_DIM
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
from audit_s88_stepA_dryrun import extract_stream_windows, summarize_paired_tuples
from manifest import build_manifest
from s88_longlife_core import (
    PHASE1_START_F,
    PHASE2_START_F,
    TAIL_START_F,
    allocate_source_slices,
    build_longlife_stream,
    get_peak_rss_mb,
)
from s90_forgetting_core import (
    GAMMA_GRID,
    build_gamma_cache_from_trace,
    extract_gamma_agnostic_trace,
    replay_with_gamma_cache,
)
from tsl_stream import Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
S88_AUDIT_PATH = V1_OUT_DIR / "s88_stepA_longlife_dryrun_audit.json"
S85_DEPLOY_PATH = V1_OUT_DIR / "s84_deploy_theta0.json"
OUT_JSON = V1_OUT_DIR / "s90_forgetting_ablation_audit.json"
OUT_LEDGER = V1_OUT_DIR / "s90_forgetting_full_precision_ledger.json"


def summarize_with_s90_flag(
    ref_mat: dict[str, list[list[float]]],
    cand_mat: dict[str, list[list[float]]],
) -> dict[str, Any]:
    s = summarize_paired_tuples(ref_mat, cand_mat)
    s["s90_3_supported"] = bool(
        s["overall_mean_diff"] > 0.0
        and s["total_wins_of_10"] >= 6
        and s["overall_lmo_reweighted_diff"] > 0.0
        and s["pos_seeds_of_10"] >= 6
    )
    return s


def eval_st_ts_mse_gamma(
    traces: dict[str, list[dict]],
    gcaches: dict[str, list[dict]],
    theta_0: np.ndarray,
    *,
    mode: str = "online",
) -> float:
    def dom_m(dom: str) -> float:
        tot = 0.0
        for ti in range(5):
            m_st, _, _ = replay_with_gamma_cache(traces[dom][ti]["ST"], gcaches[dom][ti]["ST"], theta_0, mode=mode, need_details=False)
            m_ts, _, _ = replay_with_gamma_cache(traces[dom][ti]["TS"], gcaches[dom][ti]["TS"], theta_0, mode=mode, need_details=False)
            tot += 0.5 * (m_st + m_ts)
        return tot / 5.0
    return 0.5 * (dom_m("music_dev") + dom_m("demand"))


def run_seed_reopt_gamma(
    seed: int,
    traces: dict[str, list[dict]],
    gcaches: dict[str, list[dict]],
) -> dict[str, Any]:
    """Exact same 10-seed initial pop & 400-eval budget as §88 for C_reopt(gamma*) and D_reopt(gamma*)."""
    init_20 = sample_initial_candidates(seed, POP_INIT)
    c_all = []
    for idx, (u, x) in enumerate(init_20):
        r = x_to_r(x)
        th = r * u
        obj = eval_st_ts_mse_gamma(traces, gcaches, th, mode="online")
        c_all.append({"cid": idx, "u": u, "x": x, "r": r, "theta": th, "obj": obj})
    d_all = [dict(row) for row in c_all]

    # ES for C_reopt (exact same RNG seed seed + 20000 as §88!)
    rng_c = np.random.default_rng(seed + 20000)
    next_cid = len(c_all)
    for _ in range(N_GENS):
        elites = sorted(c_all, key=lambda d: (d["obj"], d["cid"]))[:N_ELITES]
        for el in elites:
            for _ in range(N_OFFSPRING):
                u_new = normalize_u(el["u"] + DIR_MUT_STD * rng_c.standard_normal(RLS_DIM))
                x_new = reflect_interval(el["x"] + X_MUT_STD * float(rng_c.standard_normal()), 0.0, X_MAX)
                r_new = x_to_r(x_new)
                th_new = r_new * u_new
                obj_new = eval_st_ts_mse_gamma(traces, gcaches, th_new, mode="online")
                c_all.append({"cid": next_cid, "u": u_new, "x": x_new, "r": r_new, "theta": th_new, "obj": obj_new})
                next_cid += 1

    # Random search for D_reopt (exact same RNG seed seed + 30000 as §88!)
    rng_d = np.random.default_rng(seed + 30000)
    for k in range(TOTAL_BUDGET - POP_INIT):
        u = normalize_u(rng_d.standard_normal(RLS_DIM))
        x = float(rng_d.uniform(0.0, X_MAX))
        r = x_to_r(x)
        th = r * u
        obj = eval_st_ts_mse_gamma(traces, gcaches, th, mode="online")
        d_all.append({"cid": POP_INIT + k, "u": u, "x": x, "r": r, "theta": th, "obj": obj})

    def best_of(pool: list[dict]) -> dict:
        w = min(pool, key=lambda d: (d["obj"], d["cid"]))
        return {"cid": int(w["cid"]), "r": float(w["r"]), "x": float(w["x"]), "obj": float(w["obj"]), "theta": [float(v) for v in w["theta"]]}

    def ckpts(pool: list[dict]) -> dict[str, float]:
        return {str(k): float(min(pool[:k], key=lambda d: (d["obj"], d["cid"]))["obj"]) for k in (20, 100, 200, 400)}

    return {
        "seed": seed,
        "checkpoints": {"C_reopt": ckpts(c_all), "D_reopt": ckpts(d_all)},
        "C_reopt": best_of(c_all),
        "D_reopt": best_of(d_all),
    }


def extract_windows_from_trace(trace: dict[str, Any], mse_out_f: np.ndarray, ch_life: list[str | None]) -> dict[str, Any]:
    # Reuse exact §88 window extractor by supplying reset_rel & tail_rel keys
    cs_view = {
        "frame_tags": trace["frame_tags"],
        "n_life": trace["n_life"],
        "cutoff": trace["cutoff"],
        "reset_rel": PHASE2_START_F - trace["cutoff"],
        "tail_rel": TAIL_START_F - trace["cutoff"],
    }
    return extract_stream_windows(cs_view, mse_out_f, ch_life)


def main() -> None:
    t0 = time.perf_counter()
    s88 = json.loads(S88_AUDIT_PATH.read_text(encoding="utf-8"))
    s85_dep_th = np.asarray(json.loads(S85_DEPLOY_PATH.read_text(encoding="utf-8"))["theta_0"], dtype=np.float64)
    s88_B_thetas = [np.asarray(sr["B"]["theta"], dtype=np.float64) for sr in s88["seed_finalists"]]
    s88_C_thetas = [np.asarray(sr["C"]["theta"], dtype=np.float64) for sr in s88["seed_finalists"]]
    zero_th = np.zeros(RLS_DIM, dtype=np.float64)

    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    manifest = build_manifest()
    music_dev = [load_wav_16k_mono(t["path"]) for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [load_wav_16k_mono(d["path"]) for d in manifest["w_field_demand_sample"]["entries"]]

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

    # 1) Extract gamma-agnostic base traces ONCE for all 30 streams!
    t_tr0 = time.perf_counter()
    traces: dict[str, list[dict[str, dict]]] = {"music_dev": [], "demand": []}
    for dom in ("music_dev", "demand"):
        for tid, tidx, smap in tuple_specs[dom]:
            alloc = allocate_source_slices(smap, tuple_idx=tidx)
            st_dict = {}
            for sk in ("ST", "TS", "SS"):
                built = build_longlife_stream(smap, alloc, sk)
                enc = chain.encode_wave(built["wave"])
                st_dict[sk] = extract_gamma_agnostic_trace(chain, enc, f"{tid}_{sk}", built["seg_meta"])
                del built, enc
            traces[dom].append(st_dict)
            print(f"[TRACE {tid}] sec={st_dict['ST']['extract_sec']:.1f}/{st_dict['TS']['extract_sec']:.1f}/{st_dict['SS']['extract_sec']:.1f}", flush=True)
    trace_sec = round(time.perf_counter() - t_tr0, 2)
    print(f"[TRACES DONE] 30 x 241s base traces extracted in {trace_sec}s (peak RSS {get_peak_rss_mb()} MB).", flush=True)

    # Pre-evaluate static baselines (Base 5C, §89 B, §89 C_frozen) ONCE
    def eval_static_grid(thetas: list[np.ndarray]) -> tuple[dict, dict]:
        # returns ledger[dom][ti][sk][si] = windows, and ch_cache[dom][ti][sk][si] = ch_life
        led = {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music_dev", "demand")}
        chc = {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music_dev", "demand")}
        dummy_gc = {"c0_pad": None, "v_pad": None}
        for dom in ("music_dev", "demand"):
            for ti in range(5):
                for sk in ("ST", "TS", "SS"):
                    tr = traces[dom][ti][sk]
                    for th in thetas:
                        _, mf, ch = replay_with_gamma_cache(tr, dummy_gc, th, mode="static", need_details=True)
                        led[dom][ti][sk].append(extract_windows_from_trace(tr, mf, ch))
                        chc[dom][ti][sk].append(ch)
        return led, chc

    led_B, _ = eval_static_grid(s88_B_thetas)
    led_Cfroz89, ch_Cfroz89 = eval_static_grid(s88_C_thetas)

    # 2) STEP 1: Sequential Fixed-Gamma Sweep over frozen §89 10 C vectors (freeing per-gamma cache each iteration!)
    step1_ledgers: dict[str, dict] = {}
    step1_A_ledgers: dict[str, dict] = {}
    step1_zeroq_ledgers: dict[str, dict] = {}
    step1_s85_dep: dict[str, dict] = {}
    step1_prior_diag: dict[str, dict] = {}

    t_s1 = time.perf_counter()
    for g in GAMMA_GRID:
        gk = str(g)
        tg0 = time.perf_counter()
        gcaches = {
            dom: [{sk: build_gamma_cache_from_trace(traces[dom][ti][sk], g) for sk in ("ST", "TS", "SS")} for ti in range(5)]
            for dom in ("music_dev", "demand")
        }

        led_C = {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music_dev", "demand")}
        led_A = {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music_dev", "demand")}
        led_Zq = {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music_dev", "demand")}
        dep_grid = {dom: [{} for _ in range(5)] for dom in ("music_dev", "demand")}

        div_vs_froz, div_vs_zq = [], []
        s_fros, q_l2s, pr_fracs = [], [], []

        for dom in ("music_dev", "demand"):
            for ti in range(5):
                for sk in ("ST", "TS", "SS"):
                    tr = traces[dom][ti][sk]
                    gc_s = gcaches[dom][ti][sk]
                    s_fros.append(gc_s["mean_S_fro"])
                    q_l2s.append(gc_s["mean_q_l2"])
                    pr_fracs.append(gc_s["mean_prior_trace_frac"])

                    _, af, ach = replay_with_gamma_cache(tr, gc_s, zero_th, mode="online", need_details=True)
                    a_win = extract_windows_from_trace(tr, af, ach)

                    _, df, dch = replay_with_gamma_cache(tr, gc_s, s85_dep_th, mode="online", need_details=True)
                    dep_grid[dom][ti][sk] = extract_windows_from_trace(tr, df, dch)

                    fidx = tr["frame_rel_indices"]
                    for si, thC in enumerate(s88_C_thetas):
                        _, cf, cch = replay_with_gamma_cache(tr, gc_s, thC, mode="online", need_details=True)
                        _, qf, qch = replay_with_gamma_cache(tr, gc_s, thC, mode="zero_q", need_details=True)
                        led_C[dom][ti][sk].append(extract_windows_from_trace(tr, cf, cch))
                        led_A[dom][ti][sk].append(a_win)
                        led_Zq[dom][ti][sk].append(extract_windows_from_trace(tr, qf, qch))
                        if sk in ("ST", "TS") and len(fidx) > 0:
                            fch = ch_Cfroz89[dom][ti][sk][si]
                            div_vs_froz.append(float(np.mean([cch[int(i)] != fch[int(i)] for i in fidx])))
                            div_vs_zq.append(float(np.mean([cch[int(i)] != qch[int(i)] for i in fidx])))

        step1_ledgers[gk] = led_C
        step1_A_ledgers[gk] = led_A
        step1_zeroq_ledgers[gk] = led_Zq
        step1_s85_dep[gk] = dep_grid
        step1_prior_diag[gk] = {
            "mean_S_fro": round(float(np.mean(s_fros)), 3),
            "mean_q_l2": round(float(np.mean(q_l2s)), 3),
            "mean_prior_trace_frac": round(float(np.mean(pr_fracs)), 4),
            "div_C_vs_frozen_ST_TS": round(float(np.mean(div_vs_froz)), 4),
            "div_C_vs_zero_q_ST_TS": round(float(np.mean(div_vs_zq)), 4),
            "gamma_sweep_sec": round(time.perf_counter() - tg0, 2),
        }

        # Quick live print of ST+TS equal-domain mean
        mm = float(np.mean([0.5 * (led_C["music_dev"][ti]["ST"][si]["full_life"] + led_C["music_dev"][ti]["TS"][si]["full_life"]) for ti in range(5) for si in range(10)]))
        dm = float(np.mean([0.5 * (led_C["demand"][ti]["ST"][si]["full_life"] + led_C["demand"][ti]["TS"][si]["full_life"]) for ti in range(5) for si in range(10)]))
        print(
            f"[STEP 1 gamma={g:<6}] ST+TS eq={0.5*(mm+dm):.6f} (M={mm:.6f}, D={dm:.6f}) "
            f"| prior_tr={step1_prior_diag[gk]['mean_prior_trace_frac']:.3f} "
            f"| div_froz={step1_prior_diag[gk]['div_C_vs_frozen_ST_TS']:.3f} | {step1_prior_diag[gk]['gamma_sweep_sec']}s",
            flush=True,
        )

        # Explicitly free this gamma's cache per §90.2 #2!
        del gcaches
        gc.collect()

    step1_sec = round(time.perf_counter() - t_s1, 2)

    # Helper to extract [dom][ti][si] matrix from any ledger
    def mat_from(led: dict, streams: tuple[str, ...] = ("ST", "TS"), field: str = "full_life") -> dict[str, list[list[float]]]:
        return {
            dom: [
                [float(np.mean([led[dom][ti][sk][si][field] for sk in streams])) for si in range(len(SEEDS))]
                for ti in range(5)
            ]
            for dom in ("music_dev", "demand")
        }

    # Verify gamma=1.0 reproduces exact §89 C ST+TS mean (<1e-12)!
    m_c1 = mat_from(step1_ledgers["1.0"])
    c1_eq = 0.5 * (float(np.mean(m_c1["music_dev"])) + float(np.mean(m_c1["demand"])))
    assert abs(c1_eq - s88["arm_summaries_ST_TS"]["C"]["equal_domain_mean"]) < 1e-12, f"gamma=1 mismatch vs §89: {c1_eq}"

    # Summarize Step 1 across all 6 gammas
    m_B = mat_from(led_B)
    step1_summary = {}
    non1_candidates: list[tuple[float, float]] = []  # (eq_mean, -gamma) -> lowest mean, tie-break larger gamma!

    for g in GAMMA_GRID:
        gk = str(g)
        m_cg = mat_from(step1_ledgers[gk])
        sm = [float(np.mean([m_cg["music_dev"][ti][si] for ti in range(5)])) for si in range(10)]
        sd = [float(np.mean([m_cg["demand"][ti][si] for ti in range(5)])) for si in range(10)]
        seq = [0.5 * (a + b) for a, b in zip(sm, sd)]
        eq_mean = float(np.mean(seq))
        if g != 1.0:
            non1_candidates.append((eq_mean, -g))

        # Detailed windows C(1) - C(g)
        win_cmp = {}
        for sk in ("ST", "TS", "SS"):
            win_cmp[sk] = {}
            for wk in ("full_life", "H1", "H2", "H2_0_2s", "H2_2_12s", "H2_12_96s", "Tail"):
                win_cmp[sk][wk] = summarize_with_s90_flag(
                    mat_from(step1_ledgers["1.0"], (sk,), wk),
                    mat_from(step1_ledgers[gk], (sk,), wk),
                )

        # Arm A(g) & S85_DeployC(g) means
        m_ag = mat_from(step1_A_ledgers[gk])
        a_eq = 0.5 * (float(np.mean(m_ag["music_dev"])) + float(np.mean(m_ag["demand"])))
        dep_m = float(np.mean([0.5 * (step1_s85_dep[gk]["music_dev"][ti]["ST"]["full_life"] + step1_s85_dep[gk]["music_dev"][ti]["TS"]["full_life"]) for ti in range(5)]))
        dep_d = float(np.mean([0.5 * (step1_s85_dep[gk]["demand"][ti]["ST"]["full_life"] + step1_s85_dep[gk]["demand"][ti]["TS"]["full_life"]) for ti in range(5)]))

        step1_summary[gk] = {
            "gamma": g,
            "music_mean": float(np.mean(sm)),
            "demand_mean": float(np.mean(sd)),
            "equal_domain_mean": eq_mean,
            "equal_domain_pop_std": float(np.std(seq, ddof=0)),
            "equal_domain_median": float(np.median(seq)),
            "C1_minus_Cg_ST_TS": summarize_with_s90_flag(m_c1, m_cg),
            "B_minus_Cg_ST_TS": summarize_with_s90_flag(m_B, m_cg),
            "Czeroq_minus_Cg_ST_TS": summarize_with_s90_flag(mat_from(step1_zeroq_ledgers[gk]), m_cg),
            "ArmA_gamma_eq_mean": a_eq,
            "S85_DeployC_gamma_eq_mean": 0.5 * (dep_m + dep_d),
            "S85_DeployC_gamma_music": dep_m,
            "S85_DeployC_gamma_demand": dep_d,
            "prior_dominance": step1_prior_diag[gk],
            "windows_C1_minus_Cg": win_cmp,
        }

    # Select Step-2 gamma* strictly by lowest Step-1 ST+TS equal-domain mean (tie-break: larger gamma per §90.3!)
    best_eq, neg_gstar = min(non1_candidates)
    gamma_star = -neg_gstar
    print(f"\n[STEP 1 SELECTED] Best non-1 gamma* = {gamma_star} (Step-1 frozen ST+TS eq={best_eq:.6f}). Starting Step 2 re-evolution...", flush=True)

    # 3) STEP 2: Re-evolve C_reopt(gamma*) and D_reopt(gamma*) with exact same 10 seeds & 400 evals!
    t_s2 = time.perf_counter()
    gcaches_star = {
        dom: [{sk: build_gamma_cache_from_trace(traces[dom][ti][sk], gamma_star) for sk in ("ST", "TS", "SS")} for ti in range(5)]
        for dom in ("music_dev", "demand")
    }
    step2_seeds = []
    for sd in SEEDS:
        sr = run_seed_reopt_gamma(sd, traces, gcaches_star)
        step2_seeds.append(sr)
        b_obj = [r["B"]["obj"] for r in s88["seed_finalists"] if r["seed"] == sd][0]
        c1_obj = [r["C"]["obj"] for r in s88["seed_finalists"] if r["seed"] == sd][0]
        print(
            f"  [Step2 seed {sd}] C(g*)={sr['C_reopt']['obj']:.6f}(r={sr['C_reopt']['r']:.3f}) "
            f"| D(g*)={sr['D_reopt']['obj']:.6f}(r={sr['D_reopt']['r']:.3f}) "
            f"| C(1)-C(g*)={c1_obj - sr['C_reopt']['obj']:+.6f} | B-C(g*)={b_obj - sr['C_reopt']['obj']:+.6f}",
            flush=True,
        )
    step2_evo_sec = round(time.perf_counter() - t_s2, 2)

    # Full-precision evaluation of Step-2 re-evolved arms across all 30 streams & 10 seeds
    step2_ledgers: dict[str, dict] = {
        ak: {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music_dev", "demand")}
        for ak in ("C_reopt", "D_reopt", "C_reopt_frozen", "C_reopt_zero_q")
    }
    s2_div_froz, s2_div_zq = [], []
    for dom in ("music_dev", "demand"):
        for ti in range(5):
            for sk in ("ST", "TS", "SS"):
                tr = traces[dom][ti][sk]
                gc_s = gcaches_star[dom][ti][sk]
                fidx = tr["frame_rel_indices"]
                for sr in step2_seeds:
                    thC = np.asarray(sr["C_reopt"]["theta"], dtype=np.float64)
                    thD = np.asarray(sr["D_reopt"]["theta"], dtype=np.float64)
                    _, cf, cch = replay_with_gamma_cache(tr, gc_s, thC, mode="online", need_details=True)
                    _, df, dch = replay_with_gamma_cache(tr, gc_s, thD, mode="online", need_details=True)
                    _, ff, fch = replay_with_gamma_cache(tr, gc_s, thC, mode="static", need_details=True)
                    _, qf, qch = replay_with_gamma_cache(tr, gc_s, thC, mode="zero_q", need_details=True)
                    step2_ledgers["C_reopt"][dom][ti][sk].append(extract_windows_from_trace(tr, cf, cch))
                    step2_ledgers["D_reopt"][dom][ti][sk].append(extract_windows_from_trace(tr, df, dch))
                    step2_ledgers["C_reopt_frozen"][dom][ti][sk].append(extract_windows_from_trace(tr, ff, fch))
                    step2_ledgers["C_reopt_zero_q"][dom][ti][sk].append(extract_windows_from_trace(tr, qf, qch))
                    if sk in ("ST", "TS") and len(fidx) > 0:
                        s2_div_froz.append(float(np.mean([cch[int(i)] != fch[int(i)] for i in fidx])))
                        s2_div_zq.append(float(np.mean([cch[int(i)] != qch[int(i)] for i in fidx])))

    del gcaches_star
    gc.collect()

    def arm_sum(led: dict) -> dict[str, Any]:
        mat = mat_from(led)
        sm = [float(np.mean([mat["music_dev"][ti][si] for ti in range(5)])) for si in range(10)]
        sd = [float(np.mean([mat["demand"][ti][si] for ti in range(5)])) for si in range(10)]
        seq = [0.5 * (a + b) for a, b in zip(sm, sd)]
        sw_m = float(np.mean([[[led["music_dev"][ti][sk][si]["switches"] for si in range(10)] for sk in ("ST", "TS")] for ti in range(5)]))
        sw_d = float(np.mean([[[led["demand"][ti][sk][si]["switches"] for si in range(10)] for sk in ("ST", "TS")] for ti in range(5)]))
        return {
            "music_mean": float(np.mean(sm)),
            "demand_mean": float(np.mean(sd)),
            "equal_domain_mean": float(np.mean(seq)),
            "equal_domain_pop_std": float(np.std(seq, ddof=0)),
            "equal_domain_median": float(np.median(seq)),
            "per_seed_equal_domain": seq,
            "mean_switches_music": round(sw_m, 2),
            "mean_switches_demand": round(sw_d, 2),
        }

    m_cre = mat_from(step2_ledgers["C_reopt"])
    m_dre = mat_from(step2_ledgers["D_reopt"])
    m_cfz = mat_from(step2_ledgers["C_reopt_frozen"])
    m_czq = mat_from(step2_ledgers["C_reopt_zero_q"])
    m_agstar = mat_from(step1_A_ledgers[str(gamma_star)])

    step2_paired = {
        "C1_minus_Creopt": summarize_with_s90_flag(m_c1, m_cre),
        "B_minus_Creopt": summarize_with_s90_flag(m_B, m_cre),
        "Dreopt_minus_Creopt": summarize_with_s90_flag(m_dre, m_cre),
        "Agstar_minus_Creopt": summarize_with_s90_flag(m_agstar, m_cre),
        "Cfrozen_minus_Creopt": summarize_with_s90_flag(m_cfz, m_cre),
        "Czeroq_minus_Creopt": summarize_with_s90_flag(m_czq, m_cre),
        "Cfrozen_gstar_step1_minus_Creopt": summarize_with_s90_flag(mat_from(step1_ledgers[str(gamma_star)]), m_cre),
    }

    # Step 2 phase breakdown on ST, TS, SS vs B & C(1.0)
    step2_phases = {}
    for sk in ("ST", "TS", "SS"):
        step2_phases[sk] = {}
        for wk in ("full_life", "H1", "H2", "H2_0_2s", "H2_2_12s", "H2_12_96s", "Tail"):
            mb = mat_from(led_B, (sk,), wk)
            mc1 = mat_from(step1_ledgers["1.0"], (sk,), wk)
            mcr = mat_from(step2_ledgers["C_reopt"], (sk,), wk)
            step2_phases[sk][wk] = {
                "B_eq": 0.5 * (float(np.mean(mb["music_dev"])) + float(np.mean(mb["demand"]))),
                "C1_eq": 0.5 * (float(np.mean(mc1["music_dev"])) + float(np.mean(mc1["demand"]))),
                "Creopt_eq": 0.5 * (float(np.mean(mcr["music_dev"])) + float(np.mean(mcr["demand"]))),
                "B_minus_Creopt": summarize_with_s90_flag(mb, mcr),
                "C1_minus_Creopt": summarize_with_s90_flag(mc1, mcr),
            }

    code_hashes = {
        **code_digests(),
        "s88_longlife_core.py": hashlib.sha256((ROOT / "s88_longlife_core.py").read_bytes()).hexdigest()[:16],
        "s90_forgetting_core.py": hashlib.sha256((ROOT / "s90_forgetting_core.py").read_bytes()).hexdigest()[:16],
        "verify_s90_forgetting_units.py": hashlib.sha256((ROOT / "verify_s90_forgetting_units.py").read_bytes()).hexdigest()[:16],
        "audit_s90_forgetting_ablation.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }

    report = {
        "audit_version": "s90_prior_anchored_forgetting_old_dev_v1",
        "disclaimer": "OLD ENGINEERING DEV SET ONLY (5 cc0_music dev + 10 DEMAND). Step 1 (frozen C) and Step 2 (re-evolved) kept strictly separate!",
        "code_sha256_prefix": code_hashes,
        "gamma_grid": list(GAMMA_GRID),
        "selected_gamma_star": gamma_star,
        "runtime_and_resources": {
            "trace_extract_30streams_sec": trace_sec,
            "step1_6gammas_sec": step1_sec,
            "step2_reopt_10seeds_sec": step2_evo_sec,
            "peak_rss_mb": get_peak_rss_mb(),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "ref_arms_from_s89": {
            "B": arm_sum(led_B),
            "C_gamma1": arm_sum(step1_ledgers["1.0"]),
        },
        "step1_frozen_gamma_sweep": step1_summary,
        "step2_reopt_at_gamma_star": {
            "gamma_star": gamma_star,
            "seed_finalists": step2_seeds,
            "c_reopt_radii_10seeds": [round(sr["C_reopt"]["r"], 4) for sr in step2_seeds],
            "d_reopt_radii_10seeds": [round(sr["D_reopt"]["r"], 4) for sr in step2_seeds],
            "checkpoints_10seed_mean": {
                ak: {str(k): float(np.mean([sr["checkpoints"][ak][str(k)] for sr in step2_seeds])) for k in (20, 100, 200, 400)}
                for ak in ("C_reopt", "D_reopt")
            },
            "arm_summaries_ST_TS": {
                "A_gamma_star": arm_sum(step1_A_ledgers[str(gamma_star)]),
                "B_s89": arm_sum(led_B),
                "C_gamma1_s89": arm_sum(step1_ledgers["1.0"]),
                "C_frozen_step1_gstar": arm_sum(step1_ledgers[str(gamma_star)]),
                "D_reopt_gstar": arm_sum(step2_ledgers["D_reopt"]),
                "C_reopt_frozen_gstar": arm_sum(step2_ledgers["C_reopt_frozen"]),
                "C_reopt_zero_q_gstar": arm_sum(step2_ledgers["C_reopt_zero_q"]),
                "C_reopt_gstar": arm_sum(step2_ledgers["C_reopt"]),
            },
            "divergence_ST_TS": {
                "Creopt_vs_frozen": round(float(np.mean(s2_div_froz)), 4),
                "Creopt_vs_zero_q": round(float(np.mean(s2_div_zq)), 4),
            },
            "paired_comparisons_ST_TS": step2_paired,
            "phase_breakdown": step2_phases,
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_LEDGER.write_text(json.dumps({
        "B_s89": led_B,
        "step1_frozen_C_by_gamma": step1_ledgers,
        "step1_A_by_gamma": step1_A_ledgers,
        "step2_reopt_by_arm": step2_ledgers,
    }, ensure_ascii=False), encoding="utf-8")

    s2_c1 = step2_paired["C1_minus_Creopt"]
    s2_b = step2_paired["B_minus_Creopt"]
    print(
        f"\n================ SECTION 90 FORGETTING SUMMARY (gamma*={gamma_star}) ================\n"
        f"STEP 2 C(1) - C_reopt(g*): overall={s2_c1['overall_mean_diff']:+.6f} | LMO={s2_c1['overall_lmo_reweighted_diff']:+.6f} "
        f"| wins={s2_c1['total_wins_of_10']}/10 | pos_seeds={s2_c1['pos_seeds_of_10']}/10 | supported={s2_c1['s90_3_supported']}\n"
        f"STEP 2 B - C_reopt(g*)   : overall={s2_b['overall_mean_diff']:+.6f} | LMO={s2_b['overall_lmo_reweighted_diff']:+.6f} "
        f"| wins={s2_b['total_wins_of_10']}/10 | pos_seeds={s2_b['pos_seeds_of_10']}/10 | supported={s2_b['s90_3_supported']}\n"
        f"  Music B-C(g*): {s2_b['domains']['music_dev']['mean_diff']:+.6f} ({s2_b['domains']['music_dev']['wtl']}) "
        f"| Demand B-C(g*): {s2_b['domains']['demand']['mean_diff']:+.6f} ({s2_b['domains']['demand']['wtl']})\n"
        f"DONE in {report['runtime_and_resources']['total_elapsed_sec']}s (peak RSS {report['runtime_and_resources']['peak_rss_mb']} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
