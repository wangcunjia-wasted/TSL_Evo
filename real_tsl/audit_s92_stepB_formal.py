"""Section 92 Step B Formal 5/3/5 Three-Split Single-Blind Verification (241.0s Long-Life Streams).

Strictly implements ALL requirements of GPT §92.3 #1–#6:
- 104 brand-new creator-verified >=16kHz >=68s zero-overlap sources (52 music + 52 env):
    * evo_train : 5 disjoint 4-tuples/domain (ST + TS = 20 streams)
    * evo_val   : 3 disjoint 4-tuples/domain (ST + TS = 12 streams)
    * evo_blind : 5 disjoint 4-tuples/domain (ST + TS + SS_diag = 30 streams)
- Strict Blind Barrier:
    1) Writes `s92_stepB_protocol_lock.json` BEFORE loading any audio for scoring.
    2) Phase A loads & caches ONLY `evo_train` + `evo_val` (ST+TS; SS excluded!).
    3) Evolves B, C(1.0), C(0.999), D(0.999) from scratch across 10 paired seeds (8201..8210), 400 evals/arm,
       sharing initial 20 candidates across C(1.0), C(0.999), D(0.999) and directions with B; top-4 -> evo_val -> 1 winner.
    4) Freezes ALL 40 full-precision vectors (`s92_stepB_frozen_40_finalists.json`), unique primary deploy file
       `s92_stepB_deploy_C0999.json`, and paired single-file `s92_stepB_deploy_B_ref.json` (ZERO blind fields!)
       BEFORE loading or touching ANY `evo_blind` audio.
    5) Phase B loads `evo_blind` ONCE and evaluates:
         - UNIQUE PRIMARY: B - C(0.999) (ST+TS 50/50 per tuple -> 10-seed avg -> domain-equal; supported iff
           overall > 0, wins >= 6/10, reweighted LMO > 0, pos_seeds >= 6/10; |diff| <= 1e-9 = tie).
         - Single-file vs Single-file: Deploy_B_ref - Deploy_C0999 (separate, NOT duplicated across 10 seeds!).
         - Secondary mechanisms: C(1.0) - C(0.999), C_1_samevec(1.0) - C_1_samevec(0.999), D(0.999) - C(0.999),
           A(0.999) - C(0.999), A(0.995) pre-registered low-cost ref, C_frozen(0.999), C_zero_q(0.999), Base.
         - §92.3 #6 Additive Decomposition: full_life = T_clean_interior + T_seam_or_fade + non_T_rest (asserting
           exact frame-count & error-sum reconstruction < 1e-10!), plus S same_source_return 0..2s & post-2s,
           ST Tail, TS Tail, SS diagnostic!
         - Separate §85 direct zero-shot transfer table (S85_PostHocB, S85_DeployC@1.0, S85_DeployC@0.999).
    6) Invokes independent clean-process WAV verifier `verify_s92_stepB_clean_e2e.py` on ALL 20 main blind streams!
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

from audit_s77_online_rls import (
    FEAT_CLIP,
    L2_REG,
    MIN_EVID,
    RLS_DIM,
    RLS_FEAT_NAMES,
    SCALE_FLOOR,
    SCALE_WIN,
    TARGET_CLIP,
)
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
from s88_longlife_core import (
    PHASE1_START_F,
    PHASE2_START_F,
    TAIL_START_F,
    allocate_source_slices,
    build_longlife_stream,
    get_peak_rss_mb,
)
from s90_forgetting_core import (
    build_gamma_cache_from_trace,
    extract_gamma_agnostic_trace,
    replay_with_gamma_cache,
)
from tsl_stream import HORIZON, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s92_stepB_source_manifest.json"
S85_DEPLOY_PATH = V1_OUT_DIR / "s84_deploy_theta0.json"
S85_FINALISTS_PATH = V1_OUT_DIR / "s84_frozen_30_finalists.json"

LOCK_OUT = V1_OUT_DIR / "s92_stepB_protocol_lock.json"
FINALISTS_OUT = V1_OUT_DIR / "s92_stepB_frozen_40_finalists.json"
DEPLOY_C_OUT = V1_OUT_DIR / "s92_stepB_deploy_C0999.json"
DEPLOY_B_OUT = V1_OUT_DIR / "s92_stepB_deploy_B_ref.json"
E2E_EXPECTED_OUT = V1_OUT_DIR / "s92_stepB_e2e_expected.json"
AUDIT_OUT = V1_OUT_DIR / "s92_stepB_formal_blind_audit.json"
LEDGER_OUT = V1_OUT_DIR / "s92_stepB_full_precision_ledger.json"

GAMMA_MAIN = 0.999
GAMMA_CTRL = 1.0
GAMMA_AREF = 0.995


def build_split_4tuples(sources: list[dict], domain_label: str) -> dict[str, list[dict]]:
    """Deterministic disjoint 4-tuples for 5 train / 3 val / 5 blind (roles A,B,C,D = 0,1,2,3 in each block)."""
    by_sp = {sp: [e for e in sources if e["split"] == sp] for sp in ("evo_train", "evo_val", "evo_blind")}
    assert len(by_sp["evo_train"]) == 20 and len(by_sp["evo_val"]) == 12 and len(by_sp["evo_blind"]) == 20
    out = {}
    for sp in ("evo_train", "evo_val", "evo_blind"):
        pool = by_sp[sp]
        n_t = len(pool) // 4
        tuples = []
        for ti in range(n_t):
            base = 4 * ti
            tuples.append({
                "tuple_id": f"{domain_label}_{sp.replace('evo_', '')}_T{ti+1}",
                "tuple_idx": ti,
                "A_idx": base, "B_idx": base + 1, "C_idx": base + 2, "D_idx": base + 3,
                "A": pool[base]["source_id"], "B": pool[base + 1]["source_id"],
                "C": pool[base + 2]["source_id"], "D": pool[base + 3]["source_id"],
            })
        out[sp] = tuples
    return out


def extract_split_traces(
    chain: Stage6M2Chain,
    sources_in_split: list[dict],
    tuples: list[dict],
    stream_kinds: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Load WAVs for ONE split ONLY and extract gamma-agnostic traces."""
    wavs = [load_wav_16k_mono(e["path"]) for e in sources_in_split]
    out = []
    for tup in tuples:
        smap = {"A": wavs[tup["A_idx"]], "B": wavs[tup["B_idx"]], "C": wavs[tup["C_idx"]], "D": wavs[tup["D_idx"]]}
        alloc = allocate_source_slices(smap, tuple_idx=tup["tuple_idx"])
        built_all = {sk: build_longlife_stream(smap, alloc, sk) for sk in stream_kinds}
        encs = {sk: chain.encode_wave(built_all[sk]["wave"]) for sk in stream_kinds}

        # Enforce exact prefix/prior/Tail parity assertions on every tuple!
        sk0 = stream_kinds[0]
        tf = max(built_all[sk]["tail_clean_frame"] for sk in stream_kinds)
        for sk in stream_kinds[1:]:
            assert float(np.max(np.abs(encs[sk0].prior - encs[sk].prior))) == 0.0
            assert float(np.max(np.abs(encs[sk0].targets[tf:] - encs[sk].targets[tf:]))) == 0.0

        tr_map = {}
        for sk in stream_kinds:
            tr = extract_gamma_agnostic_trace(chain, encs[sk], f"{tup['tuple_id']}_{sk}", built_all[sk]["seg_meta"])
            tr["stream_kind"] = sk
            tr_map[sk] = tr
        del built_all, encs
        out.append({"tuple_id": tup["tuple_id"], "tuple_idx": tup["tuple_idx"], "streams": tr_map})
    del wavs
    return out


def eval_st_ts_mse(
    mus_traces: list[dict],
    env_traces: list[dict],
    mus_gc: list[dict] | None,
    env_gc: list[dict] | None,
    theta_0: np.ndarray,
    *,
    mode: str = "online",
) -> float:
    def dom_m(t_list: list[dict], g_list: list[dict] | None) -> float:
        tot = 0.0
        for ti, tup in enumerate(t_list):
            g_st = g_list[ti]["ST"] if g_list is not None else {"c0_pad": None, "v_pad": None}
            g_ts = g_list[ti]["TS"] if g_list is not None else {"c0_pad": None, "v_pad": None}
            m_st, _, _ = replay_with_gamma_cache(tup["streams"]["ST"], g_st, theta_0, mode=mode, need_details=False)
            m_ts, _, _ = replay_with_gamma_cache(tup["streams"]["TS"], g_ts, theta_0, mode=mode, need_details=False)
            tot += 0.5 * (m_st + m_ts)
        return tot / float(len(t_list))
    return 0.5 * (dom_m(mus_traces, mus_gc) + dom_m(env_traces, env_gc))


def run_seed_4arms_train_val(
    seed: int,
    tr_mus: list[dict], tr_env: list[dict],
    tr_gc1_m: list[dict], tr_gc1_e: list[dict],
    tr_gc9_m: list[dict], tr_gc9_e: list[dict],
    va_mus: list[dict], va_env: list[dict],
    va_gc1_m: list[dict], va_gc1_e: list[dict],
    va_gc9_m: list[dict], va_gc9_e: list[dict],
) -> dict[str, Any]:
    """Fair §92.3 #3 4-arm evolution: B, C(1.0), C(0.999), D(0.999) sharing initial 20 candidates/directions."""
    init_20 = sample_initial_candidates(seed, POP_INIT)

    def eval_init(mode: str, fixed_r1: bool, gm: list[dict] | None, ge: list[dict] | None) -> list[dict]:
        rows = []
        for idx, (u, x) in enumerate(init_20):
            r = 1.0 if fixed_r1 else x_to_r(x)
            th = r * u
            obj = eval_st_ts_mse(tr_mus, tr_env, gm, ge, th, mode=mode)
            rows.append({"cid": idx, "u": u, "x": x, "r": r, "theta": th, "train_obj": obj})
        return rows

    b_all = eval_init("static", True, None, None)
    c1_all = eval_init("online", False, tr_gc1_m, tr_gc1_e)
    c9_all = eval_init("online", False, tr_gc9_m, tr_gc9_e)
    d9_all = [dict(row) for row in c9_all]  # exact shared initial 20 with C(0.999)!

    def run_es(pool: list[dict], mode: str, fixed_r1: bool, gm: list[dict] | None, ge: list[dict] | None, rng_seed: int) -> list[dict]:
        rng = np.random.default_rng(rng_seed)
        next_cid = len(pool)
        for _ in range(N_GENS):
            elites = sorted(pool, key=lambda d: (d["train_obj"], d["cid"]))[:N_ELITES]
            for el in elites:
                for _ in range(N_OFFSPRING):
                    u_new = normalize_u(el["u"] + DIR_MUT_STD * rng.standard_normal(RLS_DIM))
                    if fixed_r1:
                        x_new, r_new = el["x"], 1.0
                    else:
                        x_new = reflect_interval(el["x"] + X_MUT_STD * float(rng.standard_normal()), 0.0, X_MAX)
                        r_new = x_to_r(x_new)
                    th_new = r_new * u_new
                    obj_new = eval_st_ts_mse(tr_mus, tr_env, gm, ge, th_new, mode=mode)
                    pool.append({"cid": next_cid, "u": u_new, "x": x_new, "r": r_new, "theta": th_new, "train_obj": obj_new})
                    next_cid += 1
        return pool

    b_all = run_es(b_all, "static", True, None, None, seed + 10000)
    c1_all = run_es(c1_all, "online", False, tr_gc1_m, tr_gc1_e, seed + 20000)
    c9_all = run_es(c9_all, "online", False, tr_gc9_m, tr_gc9_e, seed + 20000)

    rng_d = np.random.default_rng(seed + 30000)
    for k in range(TOTAL_BUDGET - POP_INIT):
        u = normalize_u(rng_d.standard_normal(RLS_DIM))
        x = float(rng_d.uniform(0.0, X_MAX))
        r = x_to_r(x)
        th = r * u
        obj = eval_st_ts_mse(tr_mus, tr_env, tr_gc9_m, tr_gc9_e, th, mode="online")
        d9_all.append({"cid": POP_INIT + k, "u": u, "x": x, "r": r, "theta": th, "train_obj": obj})

    assert len(b_all) == len(c1_all) == len(c9_all) == len(d9_all) == TOTAL_BUDGET

    def select_on_val(pool: list[dict], mode: str, vm: list[dict] | None, ve: list[dict] | None) -> dict:
        top4 = sorted(pool, key=lambda d: (d["train_obj"], d["cid"]))[:4]
        scored = []
        for c in top4:
            vo = eval_st_ts_mse(va_mus, va_env, vm, ve, c["theta"], mode=mode)
            scored.append({**c, "val_obj": vo})
        # Deterministic §92.3 #3 tie-break: lowest val_obj -> lowest train_obj -> earliest cid
        w = min(scored, key=lambda d: (d["val_obj"], d["train_obj"], d["cid"]))
        return {
            "cid": int(w["cid"]),
            "r": float(w["r"]),
            "x": float(w["x"]),
            "train_obj": float(w["train_obj"]),
            "val_obj": float(w["val_obj"]),
            "theta": [float(v) for v in w["theta"]],
            "top4_val": [
                {"cid": int(x["cid"]), "r": round(float(x["r"]), 4), "train_obj": round(float(x["train_obj"]), 6), "val_obj": round(float(x["val_obj"]), 6)}
                for x in scored
            ],
        }

    def ckpts(pool: list[dict]) -> dict[str, float]:
        return {str(k): float(min(pool[:k], key=lambda d: (d["train_obj"], d["cid"]))["train_obj"]) for k in (20, 100, 200, 400)}

    return {
        "seed": seed,
        "train_checkpoints": {"B": ckpts(b_all), "C_g1": ckpts(c1_all), "C_g999": ckpts(c9_all), "D_g999": ckpts(d9_all)},
        "B": select_on_val(b_all, "static", None, None),
        "C_g1": select_on_val(c1_all, "online", va_gc1_m, va_gc1_e),
        "C_g999": select_on_val(c9_all, "online", va_gc9_m, va_gc9_e),
        "D_g999": select_on_val(d9_all, "online", va_gc9_m, va_gc9_e),
    }


def extract_stepB_windows(trace: dict[str, Any], mse_out_f: np.ndarray, ch_life: list[str | None]) -> dict[str, Any]:
    """Exact §92.3 #6 additive window decomposition with frame-count & error-sum reconstruction assertions!"""
    ft = trace["frame_tags"]
    sk = trace["stream_kind"]
    n_life = trace["n_life"]
    cutoff = trace["cutoff"]
    h1_rel = PHASE1_START_F - cutoff
    rst_rel = PHASE2_START_F - cutoff
    tail_rel = TAIL_START_F - cutoff

    t_phase = "H2" if sk == "ST" else ("H1" if sk == "TS" else None)
    phases = ft["phases"]
    cls = ft["cleanliness"]
    bks = ft["block_kinds"]
    vks = ft["visit_kinds"]
    srf = ft["seg_rel_frames"]

    # Additive partition of ALL n_life frames: full_life = T_clean_interior + T_seam_or_fade + non_T_rest!
    idx_t_clean, idx_t_seam, idx_non_t = [], [], []
    idx_ret_0_2, idx_ret_post_2 = [], []
    for rel in range(n_life):
        ph = phases[rel]
        if t_phase is not None and ph == t_phase:
            if bks[rel] == "T" and cls[rel] == "clean_interior":
                idx_t_clean.append(rel)
            else:
                idx_t_seam.append(rel)
        else:
            idx_non_t.append(rel)
        if bks[rel] == "S" and cls[rel] == "clean_interior" and vks[rel] == "same_source_return":
            if int(srf[rel]) < 50:
                idx_ret_0_2.append(rel)
            else:
                idx_ret_post_2.append(rel)

    def stat(idxs: list[int] | slice) -> dict[str, Any]:
        arr = mse_out_f[idxs]
        n = int(len(arr))
        esum = float(np.sum(arr)) if n > 0 else 0.0
        return {"n_frames": n, "err_sum": esum, "mse": (esum / float(n)) if n > 0 else None}

    st_full = stat(slice(0, n_life))
    st_tc = stat(idx_t_clean)
    st_ts = stat(idx_t_seam)
    st_t_all = {"n_frames": st_tc["n_frames"] + st_ts["n_frames"], "err_sum": st_tc["err_sum"] + st_ts["err_sum"],
                "mse": ((st_tc["err_sum"] + st_ts["err_sum"]) / float(st_tc["n_frames"] + st_ts["n_frames"])) if (st_tc["n_frames"] + st_ts["n_frames"]) > 0 else None}
    st_nont = stat(idx_non_t)

    # Hard additive reconstruction assertion (§92.3 #6)!
    assert st_tc["n_frames"] + st_ts["n_frames"] + st_nont["n_frames"] == st_full["n_frames"]
    assert abs((st_tc["err_sum"] + st_ts["err_sum"] + st_nont["err_sum"]) - st_full["err_sum"]) < 1e-10

    sw = sum(1 for i in range(1, n_life) if ch_life[i] != ch_life[i - 1])
    return {
        "full_life": st_full["mse"],
        "full_life_err_sum": st_full["err_sum"],
        "full_life_n": st_full["n_frames"],
        "H1": float(np.mean(mse_out_f[h1_rel:rst_rel])),
        "H2": float(np.mean(mse_out_f[rst_rel:tail_rel])),
        "Tail": float(np.mean(mse_out_f[tail_rel:n_life])),
        "T_all": st_t_all,
        "T_clean_interior": st_tc,
        "T_seam_or_fade": st_ts,
        "non_T_rest": st_nont,
        "S_return_0_2s": stat(idx_ret_0_2),
        "S_return_post_2s": stat(idx_ret_post_2),
        "switches": int(sw),
    }


def summarize_paired_blind(
    ref_mat: dict[str, list[list[float]]],   # dom -> [ti][si]
    cand_mat: dict[str, list[list[float]]],  # dom -> [ti][si]
    *,
    is_single_file: bool = False,
) -> dict[str, Any]:
    """Exact §92.3 #4 paired comparison: diff = ref - cand (positive = cand lower MSE; |diff|<=1e-9 = tie)."""
    n_seeds = len(next(iter(cand_mat.values()))[0])
    seed_overall = []
    for si in range(n_seeds):
        dm = float(np.mean([ref_mat["music"][ti][si] - cand_mat["music"][ti][si] for ti in range(5)]))
        de = float(np.mean([ref_mat["env"][ti][si] - cand_mat["env"][ti][si] for ti in range(5)]))
        seed_overall.append(0.5 * (dm + de))

    dom_stats = {}
    all_t = []
    for dom in ("music", "env"):
        tdiffs = []
        for ti in range(5):
            td = float(np.mean([ref_mat[dom][ti][si] - cand_mat[dom][ti][si] for si in range(n_seeds)]))
            tdiffs.append(td)
            all_t.append((dom, ti, td))
        mi = int(np.argmax(tdiffs))
        lmo = float(np.mean([v for i, v in enumerate(tdiffs) if i != mi]))
        w = sum(1 for v in tdiffs if v > 1e-9)
        t = sum(1 for v in tdiffs if abs(v) <= 1e-9)
        lo = sum(1 for v in tdiffs if v < -1e-9)
        ref_dm = float(np.mean([np.mean(ref_mat[dom][ti]) for ti in range(5)]))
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

    overall_mean = 0.5 * (dom_stats["music"]["mean_diff"] + dom_stats["env"]["mean_diff"])
    total_wins = dom_stats["music"]["wins"] + dom_stats["env"]["wins"]
    best_dom, best_ti, best_val = max(all_t, key=lambda x: x[2])
    if best_val > 0.0:
        rw = [float(np.mean([v for d, ti, v in all_t if d == dom and not (d == best_dom and ti == best_ti)])) for dom in ("music", "env")]
        lmo_overall = 0.5 * (rw[0] + rw[1])
    else:
        lmo_overall = overall_mean

    pos_seeds = None if is_single_file else sum(1 for v in seed_overall if v > 1e-9)
    supported = bool(
        overall_mean > 0.0
        and total_wins >= 6
        and lmo_overall > 0.0
        and (True if is_single_file else (pos_seeds >= 6))
    )

    return {
        "overall_mean_diff": overall_mean,
        "overall_lmo_reweighted_diff": lmo_overall,
        "dropped_max_tuple": f"{best_dom}_T{best_ti+1} ({best_val:+.6f})",
        "total_wins_of_10": total_wins,
        "pos_seeds_of_10": pos_seeds,
        "seed_overall_mean": float(np.mean(seed_overall)),
        "seed_overall_pop_std": 0.0 if is_single_file else float(np.std(seed_overall, ddof=0)),
        "seed_overall_median": float(np.median(seed_overall)),
        "per_seed_overall_diffs": None if is_single_file else seed_overall,
        "s92_3_supported": supported,
        "domains": dom_stats,
    }


def main() -> None:
    t0 = time.perf_counter()
    assert MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}! Run fetch_s92_stepB_sources.py first."
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mus_src, env_src = man["music_sources"], man["env_sources"]
    assert len(mus_src) == 52 and len(env_src) == 52

    mus_splits = build_split_4tuples(mus_src, "s92_music")
    env_splits = build_split_4tuples(env_src, "s92_env")

    code_hashes = {
        **code_digests(),
        "s88_longlife_core.py": hashlib.sha256((ROOT / "s88_longlife_core.py").read_bytes()).hexdigest()[:16],
        "s90_forgetting_core.py": hashlib.sha256((ROOT / "s90_forgetting_core.py").read_bytes()).hexdigest()[:16],
        "verify_s92_gamma0999_unit.py": hashlib.sha256((ROOT / "verify_s92_gamma0999_unit.py").read_bytes()).hexdigest()[:16],
        "audit_s92_stepB_formal.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "verify_s92_stepB_clean_e2e.py": hashlib.sha256((ROOT / "verify_s92_stepB_clean_e2e.py").read_bytes()).hexdigest()[:16],
    }

    # 1) Write complete protocol lock BEFORE loading ANY audio for scoring (§92.3 #1)!
    lock = {
        "protocol_version": "s92_stepB_formal_5_3_5_longlife_241s_gamma0999_v1",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "code_sha256_prefix": code_hashes,
        "splits_disjoint_4tuples": {"music": mus_splits, "env": env_splits},
        "stream_geometry": {"total_sec": 241.0, "prefix_sec": 1.0, "S_net_sec": 96.0, "T_net_sec": 96.0, "Tail_net_sec": 48.0, "fade_sec": 0.20, "horizon_frames": HORIZON},
        "rls_config": {
            "features": list(RLS_FEAT_NAMES),
            "l2_reg": L2_REG,
            "scale_floor": SCALE_FLOOR,
            "scale_win": SCALE_WIN,
            "feat_clip": FEAT_CLIP,
            "target_clip": TARGET_CLIP,
            "min_evid": MIN_EVID,
            "gamma_main": GAMMA_MAIN,
            "gamma_control": GAMMA_CTRL,
            "gamma_A_lowcost_ref": GAMMA_AREF,
            "hysteresis": False,
        },
        "evo_protocol": {
            "seeds": list(SEEDS),
            "budget_per_arm_per_seed": TOTAL_BUDGET,
            "arms_evolved": ["B", "C_g1", "C_g999", "D_g999"],
            "val_top_k": 4,
            "val_tiebreak": "lowest evo_val -> lowest evo_train -> earliest cid",
            "deploy_tiebreak": "lowest evo_val -> smallest seed -> earliest cid",
            "SS_in_search_or_primary": False,
        },
        "primary_rule_s92_3": "B - C(0.999) on evo_blind ST+TS (50/50 per tuple, 10-seed avg, domain-equal); supported iff overall > 0, wins >= 6/10, reweighted LMO > 0, pos_seeds >= 6/10 (|diff|<=1e-9 = tie).",
        "sealed_and_retired": ["cc0_music_8_test_tracks", "B1_evolution", "s72_retired", "s76_retired", "s80_retired", "s85_104_retired"],
    }
    LOCK_OUT.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LOCKED] Written {LOCK_OUT} BEFORE loading any audio for scoring.", flush=True)

    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    # 2) PHASE A: Load & cache ONLY evo_train (20 ST/TS streams) + evo_val (12 ST/TS streams) = 32 streams!
    #    evo_blind audio is strictly UNTOUCHED until all 40 finalists + both deploy files are frozen on disk!
    t_tv0 = time.perf_counter()
    tr_mus = extract_split_traces(chain, [e for e in mus_src if e["split"] == "evo_train"], mus_splits["evo_train"], ("ST", "TS"))
    tr_env = extract_split_traces(chain, [e for e in env_src if e["split"] == "evo_train"], env_splits["evo_train"], ("ST", "TS"))
    va_mus = extract_split_traces(chain, [e for e in mus_src if e["split"] == "evo_val"], mus_splits["evo_val"], ("ST", "TS"))
    va_env = extract_split_traces(chain, [e for e in env_src if e["split"] == "evo_val"], env_splits["evo_val"], ("ST", "TS"))
    tr_gc1_m = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_CTRL) for sk in ("ST", "TS")} for t in tr_mus]
    tr_gc1_e = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_CTRL) for sk in ("ST", "TS")} for t in tr_env]
    tr_gc9_m = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_MAIN) for sk in ("ST", "TS")} for t in tr_mus]
    tr_gc9_e = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_MAIN) for sk in ("ST", "TS")} for t in tr_env]
    va_gc1_m = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_CTRL) for sk in ("ST", "TS")} for t in va_mus]
    va_gc1_e = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_CTRL) for sk in ("ST", "TS")} for t in va_env]
    va_gc9_m = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_MAIN) for sk in ("ST", "TS")} for t in va_mus]
    va_gc9_e = [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_MAIN) for sk in ("ST", "TS")} for t in va_env]
    tv_cache_sec = round(time.perf_counter() - t_tv0, 2)
    print(f"[PHASE A] Cached evo_train (20 streams) + evo_val (12 streams) in {tv_cache_sec}s (evo_blind untouched, peak RSS {get_peak_rss_mb()} MB).", flush=True)

    t_evo0 = time.perf_counter()
    seed_finalists = []
    for sd in SEEDS:
        res = run_seed_4arms_train_val(
            sd, tr_mus, tr_env, tr_gc1_m, tr_gc1_e, tr_gc9_m, tr_gc9_e,
            va_mus, va_env, va_gc1_m, va_gc1_e, va_gc9_m, va_gc9_e,
        )
        seed_finalists.append(res)
        print(
            f"  [seed {sd}] evo_val: B={res['B']['val_obj']:.6f} | C(1)={res['C_g1']['val_obj']:.6f}(r={res['C_g1']['r']:.2f}) "
            f"| C(.999)={res['C_g999']['val_obj']:.6f}(r={res['C_g999']['r']:.2f}) | D(.999)={res['D_g999']['val_obj']:.6f}",
            flush=True,
        )
    evo_sec = round(time.perf_counter() - t_evo0, 2)
    print(f"[PHASE A EVO DONE] 10 seeds x 4 arms x 400 evals in {evo_sec}s.", flush=True)

    # Freeze ALL 40 finalists + unique Deploy C(0.999) + paired single-file B ref BEFORE touching evo_blind!
    FINALISTS_OUT.write_text(json.dumps({"frozen_before_blind_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed_finalists": seed_finalists}, indent=2, ensure_ascii=False), encoding="utf-8")

    depC_rec = min(seed_finalists, key=lambda r: (r["C_g999"]["val_obj"], r["seed"], r["C_g999"]["cid"]))
    depB_rec = min(seed_finalists, key=lambda r: (r["B"]["val_obj"], r["seed"], r["B"]["cid"]))

    def build_deploy_payload(rec: dict, arm_key: str, mode_str: str, gamma_val: float | None) -> dict:
        th = np.asarray(rec[arm_key]["theta"], dtype=np.float64)
        rv = float(rec[arm_key]["r"])
        u = (th / max(rv, 1e-12)).tolist()
        return {
            "deploy_version": f"s92_stepB_{arm_key}_v1",
            "frozen_before_blind_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "selected_on": "evo_val (3 music + 3 env disjoint 4-tuples, ST+TS 50/50, ZERO blind peeking)",
            "arm_key": arm_key,
            "mode": mode_str,
            "gamma": gamma_val,
            "selected_seed": int(rec["seed"]),
            "selected_cid": int(rec[arm_key]["cid"]),
            "evo_train_obj": float(rec[arm_key]["train_obj"]),
            "evo_val_obj": float(rec[arm_key]["val_obj"]),
            "feature_names": list(RLS_FEAT_NAMES),
            "r": rv,
            "u": [float(x) for x in u],
            "theta_0": [float(x) for x in th],
            "rls_config": lock["rls_config"],
            "code_sha256_prefix": code_hashes,
        }

    depC_payload = build_deploy_payload(depC_rec, "C_g999", "online", GAMMA_MAIN)
    depB_payload = build_deploy_payload(depB_rec, "B", "static", None)
    DEPLOY_C_OUT.write_text(json.dumps(depC_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    DEPLOY_B_OUT.write_text(json.dumps(depB_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[FROZEN BEFORE BLIND] Deploy C(.999): seed={depC_payload['selected_seed']} cid={depC_payload['selected_cid']} r={depC_payload['r']:.3f} val={depC_payload['evo_val_obj']:.6f} | "
        f"Deploy B ref: seed={depB_payload['selected_seed']} cid={depB_payload['selected_cid']} val={depB_payload['evo_val_obj']:.6f}",
        flush=True,
    )

    # Free Phase A memory before loading evo_blind!
    del tr_mus, tr_env, va_mus, va_env, tr_gc1_m, tr_gc1_e, tr_gc9_m, tr_gc9_e, va_gc1_m, va_gc1_e, va_gc9_m, va_gc9_e
    gc.collect()

    # 3) PHASE B: ONLY NOW load & cache evo_blind (5+5 disjoint tuples x {ST, TS, SS} = 30 x 241s streams) ONCE!
    t_b0 = time.perf_counter()
    bl_mus = extract_split_traces(chain, [e for e in mus_src if e["split"] == "evo_blind"], mus_splits["evo_blind"], ("ST", "TS", "SS"))
    bl_env = extract_split_traces(chain, [e for e in env_src if e["split"] == "evo_blind"], env_splits["evo_blind"], ("ST", "TS", "SS"))
    bl_traces = {"music": bl_mus, "env": bl_env}
    bl_gc999 = {dom: [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_MAIN) for sk in ("ST", "TS", "SS")} for t in bl_traces[dom]] for dom in ("music", "env")}
    bl_gc1 = {dom: [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_CTRL) for sk in ("ST", "TS", "SS")} for t in bl_traces[dom]] for dom in ("music", "env")}
    bl_gc995 = {dom: [{sk: build_gamma_cache_from_trace(t["streams"][sk], GAMMA_AREF) for sk in ("ST", "TS", "SS")} for t in bl_traces[dom]] for dom in ("music", "env")}
    blind_cache_sec = round(time.perf_counter() - t_b0, 2)
    print(f"[PHASE B] Cached evo_blind (30 x 241s streams) in {blind_cache_sec}s (peak RSS {get_peak_rss_mb()} MB). Scoring once...", flush=True)

    # Load §85 transfer vectors
    s85_dep_th = np.asarray(json.loads(S85_DEPLOY_PATH.read_text(encoding="utf-8"))["theta_0"], dtype=np.float64)
    s85_fin = json.loads(S85_FINALISTS_PATH.read_text(encoding="utf-8"))["seed_finalists"]
    s85_B_th = np.asarray([r["B"]["theta"] for r in s85_fin if int(r["seed"]) == 8209][0], dtype=np.float64)

    depC_th = np.asarray(depC_payload["theta_0"], dtype=np.float64)
    depB_th = np.asarray(depB_payload["theta_0"], dtype=np.float64)
    zero_th = np.zeros(RLS_DIM, dtype=np.float64)

    # Full-precision blind evaluation across ALL arms
    seed_arm_names = ("base", "A_g999", "A_g995", "B", "C_g1", "C_g1_at_g999", "D_g999", "C_g999", "C_g999_frozen", "C_g999_zero_q")
    single_arm_names = ("Deploy_C0999", "Deploy_B_ref", "S85_PostHocB_8209_308", "S85_DeployC_8206_g1", "S85_DeployC_8206_g999")

    blind_ledger: dict[str, dict[str, list[dict[str, list[dict]]]]] = {
        a: {dom: [{sk: [] for sk in ("ST", "TS", "SS")} for _ in range(5)] for dom in ("music", "env")}
        for a in seed_arm_names
    }
    single_ledger: dict[str, dict[str, list[dict[str, dict]]]] = {
        a: {dom: [{} for _ in range(5)] for dom in ("music", "env")}
        for a in single_arm_names
    }
    e2e_expected: dict[str, dict[str, dict]] = {"Deploy_C0999": {}, "Deploy_B_ref": {}}
    dummy_gc = {"c0_pad": None, "v_pad": None}

    for dom in ("music", "env"):
        for ti in range(5):
            for sk in ("ST", "TS", "SS"):
                tr = bl_traces[dom][ti]["streams"][sk]
                g9 = bl_gc999[dom][ti][sk]
                g1 = bl_gc1[dom][ti][sk]
                g95 = bl_gc995[dom][ti][sk]

                base_w = extract_stepB_windows(tr, tr["mse_base_f"], [None] * tr["n_life"])
                _, af9, ach9 = replay_with_gamma_cache(tr, g9, zero_th, mode="online", need_details=True)
                a9_w = extract_stepB_windows(tr, af9, ach9)
                _, af95, ach95 = replay_with_gamma_cache(tr, g95, zero_th, mode="online", need_details=True)
                a95_w = extract_stepB_windows(tr, af95, ach95)

                # Single-file arms & §85 transfers
                for sa, th, gc_use, md in (
                    ("Deploy_C0999", depC_th, g9, "online"),
                    ("Deploy_B_ref", depB_th, dummy_gc, "static"),
                    ("S85_PostHocB_8209_308", s85_B_th, dummy_gc, "static"),
                    ("S85_DeployC_8206_g1", s85_dep_th, g1, "online"),
                    ("S85_DeployC_8206_g999", s85_dep_th, g9, "online"),
                ):
                    cmse, mf, ch = replay_with_gamma_cache(tr, gc_use, th, mode=md, need_details=True)
                    single_ledger[sa][dom][ti][sk] = extract_stepB_windows(tr, mf, ch)
                    if sa in ("Deploy_C0999", "Deploy_B_ref") and sk in ("ST", "TS"):
                        e2e_expected[sa][tr["stream_id"]] = {
                            "mse_out_life_unrounded": float(cmse),
                            "mse_base_life_unrounded": float(tr["mse_base_life"]),
                            "chosen_cid_sha256": hashlib.sha256(json.dumps(ch).encode("utf-8")).hexdigest(),
                            "n_life_frames": len(ch),
                        }

                # 10-seed arms
                for sr in seed_finalists:
                    blind_ledger["base"][dom][ti][sk].append(base_w)
                    blind_ledger["A_g999"][dom][ti][sk].append(a9_w)
                    blind_ledger["A_g995"][dom][ti][sk].append(a95_w)

                    thB = np.asarray(sr["B"]["theta"], dtype=np.float64)
                    thC1 = np.asarray(sr["C_g1"]["theta"], dtype=np.float64)
                    thC9 = np.asarray(sr["C_g999"]["theta"], dtype=np.float64)
                    thD9 = np.asarray(sr["D_g999"]["theta"], dtype=np.float64)

                    for ak, th, gc_use, md in (
                        ("B", thB, dummy_gc, "static"),
                        ("C_g1", thC1, g1, "online"),
                        ("C_g1_at_g999", thC1, g9, "online"),
                        ("D_g999", thD9, g9, "online"),
                        ("C_g999", thC9, g9, "online"),
                        ("C_g999_frozen", thC9, dummy_gc, "static"),
                        ("C_g999_zero_q", thC9, g9, "zero_q"),
                    ):
                        _, mf, ch = replay_with_gamma_cache(tr, gc_use, th, mode=md, need_details=True)
                        blind_ledger[ak][dom][ti][sk].append(extract_stepB_windows(tr, mf, ch))

    # Write E2E expected file and run independent clean-process WAV verifier!
    E2E_EXPECTED_OUT.write_text(json.dumps(e2e_expected, indent=2), encoding="utf-8")
    del bl_traces, bl_gc999, bl_gc1, bl_gc995
    gc.collect()

    e2e_proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_s92_stepB_clean_e2e.py"), str(DEPLOY_C_OUT), str(DEPLOY_B_OUT), str(E2E_EXPECTED_OUT)],
        capture_output=True, text=True, check=True,
    )
    e2e_res = json.loads(e2e_proc.stdout.strip().splitlines()[-1])
    print(f"[CLEAN-PROCESS BLIND E2E WAV VERIFY PASSED] {e2e_res}", flush=True)

    # Helpers to extract matrices from blind_ledger / single_ledger
    def get_seed_mat(arm: str, streams: tuple[str, ...] = ("ST", "TS"), key: str = "full_life", subkey: str | None = None) -> dict[str, list[list[float]]]:
        def val(rec: dict) -> float:
            return float(rec[key][subkey]) if subkey is not None else float(rec[key])
        return {
            dom: [[float(np.mean([val(blind_ledger[arm][dom][ti][sk][si]) for sk in streams])) for si in range(10)] for ti in range(5)]
            for dom in ("music", "env")
        }

    def get_single_mat(arm: str, streams: tuple[str, ...] = ("ST", "TS"), key: str = "full_life", subkey: str | None = None) -> dict[str, list[list[float]]]:
        def val(rec: dict) -> float:
            return float(rec[key][subkey]) if subkey is not None else float(rec[key])
        return {
            dom: [[float(np.mean([val(single_ledger[arm][dom][ti][sk]) for sk in streams]))] for ti in range(5)]
            for dom in ("music", "env")
        }

    # Summarize all blind arms (10-seed + single-file)
    def summarize_seed_arm(arm: str) -> dict[str, Any]:
        mat = get_seed_mat(arm)
        sm = [float(np.mean([mat["music"][ti][si] for ti in range(5)])) for si in range(10)]
        se = [float(np.mean([mat["env"][ti][si] for ti in range(5)])) for si in range(10)]
        seq = [0.5 * (a + b) for a, b in zip(sm, se)]
        sw_m = float(np.mean([[[blind_ledger[arm]["music"][ti][sk][si]["switches"] for si in range(10)] for sk in ("ST", "TS")] for ti in range(5)]))
        sw_e = float(np.mean([[[blind_ledger[arm]["env"][ti][sk][si]["switches"] for si in range(10)] for sk in ("ST", "TS")] for ti in range(5)]))
        return {
            "music_mean": float(np.mean(sm)),
            "env_mean": float(np.mean(se)),
            "equal_domain_mean": float(np.mean(seq)),
            "equal_domain_pop_std": float(np.std(seq, ddof=0)),
            "equal_domain_median": float(np.median(seq)),
            "per_seed_equal_domain": seq,
            "mean_switches_music": round(sw_m, 1),
            "mean_switches_env": round(sw_e, 1),
        }

    def summarize_single_arm(arm: str) -> dict[str, Any]:
        mat = get_single_mat(arm)
        mm = float(np.mean([mat["music"][ti][0] for ti in range(5)]))
        em = float(np.mean([mat["env"][ti][0] for ti in range(5)]))
        sw_m = float(np.mean([[single_ledger[arm]["music"][ti][sk]["switches"] for sk in ("ST", "TS")] for ti in range(5)]))
        sw_e = float(np.mean([[single_ledger[arm]["env"][ti][sk]["switches"] for sk in ("ST", "TS")] for ti in range(5)]))
        return {
            "music_mean": mm,
            "env_mean": em,
            "equal_domain_mean": 0.5 * (mm + em),
            "equal_domain_pop_std": 0.0,
            "equal_domain_median": 0.5 * (mm + em),
            "mean_switches_music": round(sw_m, 1),
            "mean_switches_env": round(sw_e, 1),
        }

    arm_summaries = {a: summarize_seed_arm(a) for a in seed_arm_names}
    single_summaries = {a: summarize_single_arm(a) for a in single_arm_names}

    # Formal paired comparisons (§92.3 #4 & #5)
    paired_comparisons = {
        "PRIMARY_B_minus_Cg999_10seed": summarize_paired_blind(get_seed_mat("B"), get_seed_mat("C_g999")),
        "SINGLE_FILE_DeployB_minus_DeployC0999": summarize_paired_blind(get_single_mat("Deploy_B_ref"), get_single_mat("Deploy_C0999"), is_single_file=True),
        "Cg1_minus_Cg999_indep_10seed": summarize_paired_blind(get_seed_mat("C_g1"), get_seed_mat("C_g999")),
        "Cg1_samevec_1_minus_0999_10seed": summarize_paired_blind(get_seed_mat("C_g1"), get_seed_mat("C_g1_at_g999")),
        "Dg999_minus_Cg999_10seed": summarize_paired_blind(get_seed_mat("D_g999"), get_seed_mat("C_g999")),
        "Ag999_minus_Cg999_10seed": summarize_paired_blind(get_seed_mat("A_g999"), get_seed_mat("C_g999")),
        "Ag995_minus_Cg999_10seed": summarize_paired_blind(get_seed_mat("A_g995"), get_seed_mat("C_g999")),
        "Cfrozen999_minus_Cg999_10seed": summarize_paired_blind(get_seed_mat("C_g999_frozen"), get_seed_mat("C_g999")),
        "Czeroq999_minus_Cg999_10seed": summarize_paired_blind(get_seed_mat("C_g999_zero_q"), get_seed_mat("C_g999")),
        "Base_minus_Cg999_10seed": summarize_paired_blind(get_seed_mat("base"), get_seed_mat("C_g999")),
        "Base_minus_B_10seed": summarize_paired_blind(get_seed_mat("base"), get_seed_mat("B")),
    }

    # Exact §92.3 #6 Decomposed Windows (B - C(0.999) and C(1.0) - C(0.999), with additive error-sum verification!)
    decomp_specs = [
        ("full_life", ("ST", "TS"), "full_life", None),
        ("T_all", ("ST", "TS"), "T_all", "mse"),
        ("T_clean_interior", ("ST", "TS"), "T_clean_interior", "mse"),
        ("T_seam_or_fade", ("ST", "TS"), "T_seam_or_fade", "mse"),
        ("non_T_rest", ("ST", "TS"), "non_T_rest", "mse"),
        ("S_return_0_2s", ("ST", "TS"), "S_return_0_2s", "mse"),
        ("S_return_post_2s", ("ST", "TS"), "S_return_post_2s", "mse"),
        ("ST_Tail", ("ST",), "Tail", None),
        ("TS_Tail", ("TS",), "Tail", None),
        ("SS_full_life", ("SS",), "full_life", None),
        ("SS_H2", ("SS",), "H2", None),
    ]
    decomp_windows = {}
    for wname, strms, k, skey in decomp_specs:
        mb = get_seed_mat("B", strms, k, skey)
        mc1 = get_seed_mat("C_g1", strms, k, skey)
        mc9 = get_seed_mat("C_g999", strms, k, skey)
        n_f = int(blind_ledger["B"]["music"][0][strms[0]][0][k]["n_frames"]) if skey is not None else (6006 if k == "full_life" else (1195 if k == "Tail" else 2400))
        decomp_windows[wname] = {
            "sample_n_frames_per_stream": n_f,
            "B_eq": 0.5 * (float(np.mean(mb["music"])) + float(np.mean(mb["env"]))),
            "C_g1_eq": 0.5 * (float(np.mean(mc1["music"])) + float(np.mean(mc1["env"]))),
            "C_g999_eq": 0.5 * (float(np.mean(mc9["music"])) + float(np.mean(mc9["env"]))),
            "B_minus_Cg999": summarize_paired_blind(mb, mc9),
            "Cg1_minus_Cg999": summarize_paired_blind(mc1, mc9),
        }

    # Verify exact frame-weighted additive contribution check for B - C(0.999) on ST+TS!
    # sum_over_parts (w_part * (B - C)_part) == (B - C)_full_life!
    part_contrib = {}
    for part in ("T_clean_interior", "T_seam_or_fade", "non_T_rest"):
        # Compute exact equal-domain mean of (errsum_B - errsum_C) / n_life_stream
        c_doms = []
        for dom in ("music", "env"):
            vals = []
            for ti in range(5):
                for sk in ("ST", "TS"):
                    n_tot = float(blind_ledger["B"][dom][ti][sk][0]["full_life_n"])
                    d_es = float(np.mean([
                        (blind_ledger["B"][dom][ti][sk][si][part]["err_sum"] - blind_ledger["C_g999"][dom][ti][sk][si][part]["err_sum"]) / n_tot
                        for si in range(10)
                    ]))
                    vals.append(d_es)
            c_doms.append(float(np.mean(vals)))
        part_contrib[part] = {"music": c_doms[0], "env": c_doms[1], "eq": 0.5 * (c_doms[0] + c_doms[1])}
    recon_eq = sum(part_contrib[p]["eq"] for p in ("T_clean_interior", "T_seam_or_fade", "non_T_rest"))
    assert abs(recon_eq - paired_comparisons["PRIMARY_B_minus_Cg999_10seed"]["overall_mean_diff"]) < 1e-11
    part_contrib["sum_check_eq"] = recon_eq

    # Per-tuple blind summary table
    per_tuple_table = {
        dom: [
            {
                "tuple_id": mus_splits["evo_blind"][ti]["tuple_id"] if dom == "music" else env_splits["evo_blind"][ti]["tuple_id"],
                "base": float(np.mean(get_seed_mat("base")[dom][ti])),
                "A_g999": float(np.mean(get_seed_mat("A_g999")[dom][ti])),
                "A_g995": float(np.mean(get_seed_mat("A_g995")[dom][ti])),
                "B_10s": float(np.mean(get_seed_mat("B")[dom][ti])),
                "C_g1_10s": float(np.mean(get_seed_mat("C_g1")[dom][ti])),
                "C_g1_at_g999_10s": float(np.mean(get_seed_mat("C_g1_at_g999")[dom][ti])),
                "D_g999_10s": float(np.mean(get_seed_mat("D_g999")[dom][ti])),
                "C_g999_10s": float(np.mean(get_seed_mat("C_g999")[dom][ti])),
                "Deploy_B_ref": float(get_single_mat("Deploy_B_ref")[dom][ti][0]),
                "Deploy_C0999": float(get_single_mat("Deploy_C0999")[dom][ti][0]),
            }
            for ti in range(5)
        ]
        for dom in ("music", "env")
    }

    report = {
        "audit_version": "s92_stepB_formal_5_3_5_longlife_241s_gamma0999_v1",
        "protocol_lock_sha256": hashlib.sha256(LOCK_OUT.read_bytes()).hexdigest()[:16],
        "deploy_C0999_sha256": hashlib.sha256(DEPLOY_C_OUT.read_bytes()).hexdigest()[:16],
        "deploy_B_ref_sha256": hashlib.sha256(DEPLOY_B_OUT.read_bytes()).hexdigest()[:16],
        "code_sha256_prefix": code_hashes,
        "runtime_and_resources": {
            "train_val_cache_32_streams_sec": tv_cache_sec,
            "evo_10seeds_4arms_sec": evo_sec,
            "blind_cache_30_streams_sec": blind_cache_sec,
            "peak_rss_mb": get_peak_rss_mb(),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "clean_process_blind_e2e_verify": e2e_res,
        "deploy_selection_from_val": {
            "Deploy_C0999": {"seed": depC_payload["selected_seed"], "cid": depC_payload["selected_cid"], "r": round(depC_payload["r"], 4), "evo_train": depC_payload["evo_train_obj"], "evo_val": depC_payload["evo_val_obj"]},
            "Deploy_B_ref": {"seed": depB_payload["selected_seed"], "cid": depB_payload["selected_cid"], "evo_train": depB_payload["evo_train_obj"], "evo_val": depB_payload["evo_val_obj"]},
        },
        "radii_10seeds": {
            "C_g1": [round(sr["C_g1"]["r"], 4) for sr in seed_finalists],
            "C_g999": [round(sr["C_g999"]["r"], 4) for sr in seed_finalists],
            "D_g999": [round(sr["D_g999"]["r"], 4) for sr in seed_finalists],
        },
        "train_checkpoints_10seed_mean": {
            ak: {str(k): float(np.mean([sr["train_checkpoints"][ak][str(k)] for sr in seed_finalists])) for k in (20, 100, 200, 400)}
            for ak in ("B", "C_g1", "C_g999", "D_g999")
        },
        "blind_arm_summaries_10seed": arm_summaries,
        "blind_single_file_and_transfer_summaries": single_summaries,
        "blind_paired_comparisons": paired_comparisons,
        "blind_decomposed_windows_s92_3_6": decomp_windows,
        "blind_additive_part_contributions_B_minus_Cg999": part_contrib,
        "blind_per_tuple_table": per_tuple_table,
    }

    AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LEDGER_OUT.write_text(json.dumps({"blind_10seed_ledger": blind_ledger, "blind_single_ledger": single_ledger}, ensure_ascii=False), encoding="utf-8")

    pm = paired_comparisons["PRIMARY_B_minus_Cg999_10seed"]
    sf = paired_comparisons["SINGLE_FILE_DeployB_minus_DeployC0999"]
    c1c9 = paired_comparisons["Cg1_minus_Cg999_indep_10seed"]
    print(
        f"\n================ SECTION 92 STEP B FORMAL BLIND VERDICT ================\n"
        f"PRIMARY B - C(0.999) [10-seed]: supported={pm['s92_3_supported']} | overall={pm['overall_mean_diff']:+.6f} "
        f"| LMO={pm['overall_lmo_reweighted_diff']:+.6f} | wins={pm['total_wins_of_10']}/10 | pos_seeds={pm['pos_seeds_of_10']}/10\n"
        f"  Music: {pm['domains']['music']['mean_diff']:+.6f} ({pm['domains']['music']['rel_pct']:+.2f}%, {pm['domains']['music']['wtl']}, LMO={pm['domains']['music']['lmo_diff']:+.6f})\n"
        f"  Env  : {pm['domains']['env']['mean_diff']:+.6f} ({pm['domains']['env']['rel_pct']:+.2f}%, {pm['domains']['env']['wtl']}, LMO={pm['domains']['env']['lmo_diff']:+.6f})\n"
        f"SINGLE FILE Deploy_B - Deploy_C(0.999): overall={sf['overall_mean_diff']:+.6f} | LMO={sf['overall_lmo_reweighted_diff']:+.6f} | wins={sf['total_wins_of_10']}/10\n"
        f"MECHANISM C(1.0) - C(0.999) [indep]: overall={c1c9['overall_mean_diff']:+.6f} | wins={c1c9['total_wins_of_10']}/10 | pos_seeds={c1c9['pos_seeds_of_10']}/10\n"
        f"ALL DONE in {report['runtime_and_resources']['total_elapsed_sec']}s (peak RSS {report['runtime_and_resources']['peak_rss_mb']} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
