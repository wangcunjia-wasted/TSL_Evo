"""Section 84 Formal 5/3/5 Three-Split Evolution & Single-Blind Deployment Verification.

Strictly implements ALL requirements of GPT §81.2, §82.3, §84.2, and §84.3:
- 104 brand-new >=16kHz zero-overlap sources (52 music + 52 env = 13 disjoint 4-tuples/domain):
    * evo_train : 5 disjoint 4-tuples/domain (20 streams/domain = 40 streams)
    * evo_val   : 3 disjoint 4-tuples/domain (12 streams/domain = 24 streams)
    * evo_blind : 5 disjoint 4-tuples/domain (20 streams/domain = 40 streams)
- Strict blind barrier:
    1) Writes `s84_formal_protocol_lock.json` BEFORE any TSL/RLS scoring.
    2) Loads & caches ONLY `evo_train` + `evo_val`.
    3) Runs 10 paired seeds (8201..8210), 400 evals/arm on `evo_train` for B/C/D; sends top-4 per arm per seed
       to `evo_val` to freeze 30 full-precision finalist vectors + selects SINGLE deployment `theta_0` purely on
       `evo_val` (tie-break: smaller seed -> earlier cid). Writes `s84_deploy_theta0.json` (ZERO blind answers!)
       and `s84_frozen_30_finalists.json` BEFORE loading or caching ANY `evo_blind` audio.
    4) ONLY THEN loads & caches `evo_blind` (40 streams) and evaluates once!
- Exact §84.2 fixes:
    * Conditional windows (`first_2s_after_ready`, `after_first_2s`) mark 0-opportunity streams missing (NO 0-filling!)
      and report exact coverage; `full_life` always includes ALL streams & combos.
    * Full-precision vectors & per-seed `C_frozen` scores saved and cross-verified (exact pop std & median).
    * Hierarchically equal-weighted cumulative error-savings curves (stream -> combo -> domain -> 2-domain) plotted
      both from birth AND from first eligible opportunity (including separate Music & Env curves).
    * Independent clean-process subprocess (`verify_s84_deploy_clean_e2e.py`) verifies feature order, full `rls_config`,
      code SHA256s, exact 0 frame decision diffs, and unrounded per-stream MSE across all 40 blind streams!
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import tracemalloc
from typing import Any

import numpy as np

from audit_return_did import A_DUR_SEC, FADE_SEC, P_DUR_SEC, join_crossfade
from audit_return_replication import B_LONG_SEC, to_clean_frame_span
from audit_s75_blind_selector import BLIND_OFFSETS, build_disjoint_4tuples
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
    build_cached_stream,
    normalize_u,
    reflect_interval,
    replay_cached_stream,
    sample_initial_candidates,
    x_to_r,
)
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s84_formal_source_manifest.json"
LOCK_OUT = V1_OUT_DIR / "s84_formal_protocol_lock.json"
FINALISTS_OUT = V1_OUT_DIR / "s84_frozen_30_finalists.json"
DEPLOY_OUT = V1_OUT_DIR / "s84_deploy_theta0.json"
E2E_EXPECTED_OUT = V1_OUT_DIR / "s84_deploy_e2e_expected.json"
AUDIT_OUT = V1_OUT_DIR / "s84_formal_evo_blind_audit.json"
CURVE_BIRTH_SVG = V1_OUT_DIR / "s84_blind_cum_savings_from_birth.svg"
CURVE_READY_SVG = V1_OUT_DIR / "s84_blind_cum_savings_from_first_ready.svg"


def build_split_combos(sources: list[dict], domain_label: str) -> dict[str, list[dict]]:
    by_sp = {sp: [e for e in sources if e["split"] == sp] for sp in ("evo_train", "evo_val", "evo_blind")}
    assert len(by_sp["evo_train"]) == 20 and len(by_sp["evo_val"]) == 12 and len(by_sp["evo_blind"]) == 20
    return {
        sp: build_disjoint_4tuples(by_sp[sp], f"{domain_label}_{sp.replace('evo_', '')}")
        for sp in ("evo_train", "evo_val", "evo_blind")
    }


def cache_split_combos(
    chain: Stage6M2Chain,
    sources_in_split: list[dict],
    combos: list[dict],
) -> list[dict]:
    """Load WAVs for ONE split ONLY and build 4 cached crossover streams per disjoint 4-tuple combo."""
    wavs = [load_wav_16k_mono(e["path"]) for e in sources_in_split]
    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    b_n = int(round(B_LONG_SEC * SR))
    p_s = int(round(BLIND_OFFSETS["p"] * SR))
    x1_s = int(round(BLIND_OFFSETS["x1"] * SR))
    x2_s = int(round(BLIND_OFFSETS["x2"] * SR))
    b_s = int(round(BLIND_OFFSETS["b_long"] * SR))

    cached_combos = []
    for c in combos:
        wp = wavs[c["P_idx"]][p_s : p_s + p_n]
        wa1 = wavs[c["A_idx"]][x1_s : x1_s + a_n]
        wa2 = wavs[c["A_idx"]][x2_s : x2_s + a_n]
        wc1 = wavs[c["C_idx"]][x1_s : x1_s + a_n]
        wc2 = wavs[c["C_idx"]][x2_s : x2_s + a_n]
        wb = wavs[c["B_idx"]][b_s : b_s + b_n]

        streams = {}
        for skey, s1, s2 in (("AA", wa1, wa2), ("AC", wa1, wc2), ("CA", wc1, wa2), ("CC", wc1, wc2)):
            wave, spans = join_crossfade([wp, s1, wb, s2], fade_n)
            enc = chain.encode_wave(wave)
            a2_f = max(to_clean_frame_span(spans[3])[0], FIRST_OUTPUT + HORIZON)
            streams[skey] = build_cached_stream(chain, enc, a2_f, f"{c['combo_id']}_{skey}")

        cached_combos.append({
            "combo_id": c["combo_id"],
            "A": c["A"], "C": c["C"], "P": c["P"], "B": c["B"],
            "streams": streams,
        })
    return cached_combos


def eval_combos_mse(
    music_combos: list[dict],
    env_combos: list[dict],
    theta_0: np.ndarray,
    *,
    mode: str = "online",
) -> float:
    """Domain-equal-weighted, combo-equal-weighted, 4-stream-equal-weighted full-life MSE."""
    def dom_m(c_list: list[dict]) -> float:
        tot = 0.0
        for c in c_list:
            s_m = 0.0
            for sk in ("AA", "AC", "CA", "CC"):
                m, _, _, _ = replay_cached_stream(c["streams"][sk], theta_0, mode=mode, need_choices=False)
                s_m += m
            tot += 0.25 * s_m
        return tot / float(len(c_list))
    return 0.5 * (dom_m(music_combos) + dom_m(env_combos))


def run_seed_train_and_val(
    seed: int,
    train_music: list[dict],
    train_env: list[dict],
    val_music: list[dict],
    val_env: list[dict],
) -> dict:
    """Run B/C/D x 400 evals on evo_train, then select 1 winner per arm from top-4 train candidates on evo_val."""
    init_20 = sample_initial_candidates(seed, POP_INIT)

    def eval_init(mode: str, fixed_r1: bool) -> list[dict]:
        rows = []
        for idx, (u, x) in enumerate(init_20):
            r = 1.0 if fixed_r1 else x_to_r(x)
            th = r * u
            obj = eval_combos_mse(train_music, train_env, th, mode=mode)
            rows.append({"cid": idx, "u": u, "x": x, "r": r, "theta": th, "train_obj": obj})
        return rows

    b_all = eval_init("static", True)
    c_all = eval_init("online", False)
    d_all = [dict(row) for row in c_all]  # exact shared initial 20!

    def run_es(pool_all: list[dict], mode: str, fixed_r1: bool, rng_seed: int) -> list[dict]:
        rng = np.random.default_rng(rng_seed)
        next_cid = len(pool_all)
        for _ in range(N_GENS):
            elites = sorted(pool_all, key=lambda d: (d["train_obj"], d["cid"]))[:N_ELITES]
            for el in elites:
                for _ in range(N_OFFSPRING):
                    u_new = normalize_u(el["u"] + DIR_MUT_STD * rng.standard_normal(RLS_DIM))
                    if fixed_r1:
                        x_new, r_new = el["x"], 1.0
                    else:
                        x_new = reflect_interval(el["x"] + X_MUT_STD * float(rng.standard_normal()), 0.0, X_MAX)
                        r_new = x_to_r(x_new)
                    th_new = r_new * u_new
                    obj_new = eval_combos_mse(train_music, train_env, th_new, mode=mode)
                    pool_all.append({"cid": next_cid, "u": u_new, "x": x_new, "r": r_new, "theta": th_new, "train_obj": obj_new})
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
        obj = eval_combos_mse(train_music, train_env, th, mode="online")
        d_all.append({"cid": POP_INIT + k, "u": u, "x": x, "r": r, "theta": th, "train_obj": obj})

    assert len(b_all) == len(c_all) == len(d_all) == TOTAL_BUDGET

    def select_on_val(pool_all: list[dict], mode: str) -> dict:
        top4 = sorted(pool_all, key=lambda d: (d["train_obj"], d["cid"]))[:4]
        val_scored = []
        for cand in top4:
            v_obj = eval_combos_mse(val_music, val_env, cand["theta"], mode=mode)
            val_scored.append({**cand, "val_obj": v_obj})
        # Deterministic tie-break: lowest val_obj -> lowest train_obj -> earlier cid
        winner = min(val_scored, key=lambda d: (d["val_obj"], d["train_obj"], d["cid"]))
        return {
            "cid": int(winner["cid"]),
            "r": float(winner["r"]),
            "x": float(winner["x"]),
            "train_obj": float(winner["train_obj"]),
            "val_obj": float(winner["val_obj"]),
            "theta": [float(v) for v in winner["theta"]],
            "top4_val_summary": [
                {"cid": int(x["cid"]), "r": round(float(x["r"]), 4), "train_obj": round(float(x["train_obj"]), 6), "val_obj": round(float(x["val_obj"]), 6)}
                for x in val_scored
            ],
        }

    def ckpts(pool_all: list[dict]) -> dict[str, float]:
        return {str(k): round(min(pool_all[:k], key=lambda d: (d["train_obj"], d["cid"]))["train_obj"], 6) for k in (20, 100, 200, 400)}

    win_B = select_on_val(b_all, "static")
    win_C = select_on_val(c_all, "online")
    win_D = select_on_val(d_all, "online")
    c_froz_train = eval_combos_mse(train_music, train_env, np.asarray(win_C["theta"]), mode="static")
    c_froz_val = eval_combos_mse(val_music, val_env, np.asarray(win_C["theta"]), mode="static")

    return {
        "seed": seed,
        "train_checkpoints": {"B": ckpts(b_all), "C": ckpts(c_all), "D": ckpts(d_all)},
        "B": win_B,
        "C": win_C,
        "C_frozen": {"train_obj": float(c_froz_train), "val_obj": float(c_froz_val), "theta": win_C["theta"]},
        "D": win_D,
    }


def eval_arm_on_blind_combo(combo: dict, theta_0: np.ndarray, *, mode: str = "online") -> dict:
    """Evaluate one theta_0 on all 4 streams of a blind combo, preserving conditional-window missingness (§84.2 #1)."""
    stream_out = {}
    for sk in ("AA", "AC", "CA", "CC"):
        cs = combo["streams"][sk]
        mse_life, g_f, ch_life, nz = replay_cached_stream(cs, theta_0, mode=mode, need_choices=True)
        n_life = cs["n_life"]
        mse_out_f = cs["mse_base_f"] - g_f
        a2_rel = cs["a2_rel"]
        fr_rel = cs["first_ready_rel"]

        w_p02 = slice(a2_rel, min(a2_rel + 50, n_life))
        if fr_rel is not None:
            w_f2 = slice(fr_rel, min(fr_rel + 50, n_life))
            w_after_f2 = slice(min(fr_rel + 50, n_life), n_life)
            mse_f2 = float(np.mean(mse_out_f[w_f2])) if w_f2.stop > w_f2.start else None
            mse_af2 = float(np.mean(mse_out_f[w_after_f2])) if w_after_f2.stop > w_after_f2.start else None
            # Verify 0.0 diff strictly before first_ready_rel!
            if fr_rel > 0:
                assert float(np.max(np.abs(g_f[:fr_rel]))) == 0.0
        else:
            mse_f2 = None
            mse_af2 = None

        sw = sum(1 for i in range(1, n_life) if ch_life[i] != ch_life[i - 1])
        stream_out[sk] = {
            "stream_id": cs["stream_id"],
            "n_ready_frames": cs["n_ready_frames"],
            "first_ready_rel": fr_rel,
            "a2_rel": a2_rel,
            "mse_base_life": cs["mse_base_life"],
            "mse_out_life": mse_life,
            "mse_p02": float(np.mean(mse_out_f[w_p02])),
            "mse_first2s": mse_f2,
            "mse_after_first2s": mse_af2,
            "switches": sw,
            "mse_out_f": mse_out_f,  # stripped before JSON
            "ch_life": ch_life,      # stripped before JSON
        }

    combo_mse_life = float(np.mean([stream_out[k]["mse_out_life"] for k in ("AA", "AC", "CA", "CC")]))
    combo_mse_p02 = float(np.mean([stream_out[k]["mse_p02"] for k in ("AA", "AC", "CA", "CC")]))
    combo_sw = float(np.mean([stream_out[k]["switches"] for k in ("AA", "AC", "CA", "CC")]))
    return {
        "combo_id": combo["combo_id"],
        "mse_life": combo_mse_life,
        "mse_p02": combo_mse_p02,
        "mean_switches": combo_sw,
        "streams": stream_out,
    }


def summarize_paired_comparison(
    ref_by_dom: dict[str, list[list[float]]],   # dom -> [combo_idx][seed_idx] = ref_mse
    cand_by_dom: dict[str, list[list[float]]],  # dom -> [combo_idx][seed_idx] = cand_mse
) -> dict:
    """Exact §84.3 #3 paired comparison: diff = ref_mse - cand_mse (positive = cand lower MSE!)."""
    dom_stats = {}
    all_combo_diffs: list[tuple[str, int, float]] = []
    n_seeds = len(next(iter(cand_by_dom.values()))[0])

    # Per-seed overall 2-domain equal-weighted diff
    seed_overall_diffs = []
    for sd_i in range(n_seeds):
        dm_vals = []
        for dom in ("music", "env"):
            c_diffs = [ref_by_dom[dom][ci][sd_i] - cand_by_dom[dom][ci][sd_i] for ci in range(len(cand_by_dom[dom]))]
            dm_vals.append(float(np.mean(c_diffs)))
        seed_overall_diffs.append(0.5 * (dm_vals[0] + dm_vals[1]))

    for dom in ("music", "env"):
        n_c = len(cand_by_dom[dom])
        combo_diffs = []
        for ci in range(n_c):
            d_seeds = [ref_by_dom[dom][ci][si] - cand_by_dom[dom][ci][si] for si in range(n_seeds)]
            cd = float(np.mean(d_seeds))
            combo_diffs.append(cd)
            all_combo_diffs.append((dom, ci, cd))
        mi = int(np.argmax(combo_diffs))
        lmo = float(np.mean([v for i, v in enumerate(combo_diffs) if i != mi])) if n_c > 1 else combo_diffs[0]
        w = sum(1 for v in combo_diffs if v > 1e-9)
        t = sum(1 for v in combo_diffs if abs(v) <= 1e-9)
        lo = sum(1 for v in combo_diffs if v < -1e-9)
        ref_dom_mean = float(np.mean([np.mean(ref_by_dom[dom][ci]) for ci in range(n_c)]))
        mean_diff = float(np.mean(combo_diffs))
        dom_stats[dom] = {
            "mean_diff": round(mean_diff, 6),
            "rel_pct": round(100.0 * mean_diff / ref_dom_mean, 3) if ref_dom_mean > 1e-12 else 0.0,
            "median_diff": round(float(np.median(combo_diffs)), 6),
            "lmo_diff": round(lmo, 6),
            "worst_combo_diff": round(float(min(combo_diffs)), 6),
            "wtl": f"{w}/{t}/{lo}",
            "wins": w,
            "per_combo_diffs": [round(v, 6) for v in combo_diffs],
        }

    # §84.3 #3 leave-max-positive-combo-out re-weighted across domains
    overall_mean = 0.5 * (dom_stats["music"]["mean_diff"] + dom_stats["env"]["mean_diff"])
    total_wins = dom_stats["music"]["wins"] + dom_stats["env"]["wins"]
    total_combos = len(cand_by_dom["music"]) + len(cand_by_dom["env"])
    best_dom, best_ci, best_val = max(all_combo_diffs, key=lambda x: x[2])
    if best_val > 0.0:
        reweighted = []
        for dom in ("music", "env"):
            vals = [v for d, ci, v in all_combo_diffs if d == dom and not (d == best_dom and ci == best_ci)]
            reweighted.append(float(np.mean(vals)))
        lmo_overall = 0.5 * (reweighted[0] + reweighted[1])
    else:
        lmo_overall = overall_mean

    pos_seeds = sum(1 for v in seed_overall_diffs if v > 1e-9)
    supported = bool(
        overall_mean > 0.0
        and total_wins > (total_combos / 2.0)
        and lmo_overall > 0.0
        and pos_seeds >= 6
    )

    return {
        "overall_mean_diff": round(overall_mean, 6),
        "overall_lmo_reweighted_diff": round(lmo_overall, 6),
        "dropped_max_combo": f"{best_dom}_C{best_ci+1} ({best_val:+.6f})",
        "total_wins_of_10": total_wins,
        "pos_seeds_of_10": pos_seeds,
        "seed_overall_mean": round(float(np.mean(seed_overall_diffs)), 6),
        "seed_overall_pop_std": round(float(np.std(seed_overall_diffs, ddof=0)), 6),
        "seed_overall_median": round(float(np.median(seed_overall_diffs)), 6),
        "per_seed_overall_diffs": [round(v, 6) for v in seed_overall_diffs],
        "s84_3_supported": supported,
        "domains": dom_stats,
    }


def save_savings_svg(
    curves: dict[str, np.ndarray],
    x_sec: np.ndarray,
    title: str,
    xlabel: str,
    vlines: list[tuple[float, str]],
    out_svg: Path,
) -> None:
    """Zero-dependency vector SVG cumulative MSE savings curve (MSE_A - MSE_C, higher = C saves more!)."""
    n = min(len(x_sec), min(len(v) for v in curves.values()))
    xs = x_sec[:n]
    x_min, x_max = float(xs[0]), float(xs[-1])
    y_min = min(0.0, min(float(np.min(v[:n])) for v in curves.values()))
    y_max = max(0.05, max(float(np.max(v[:n])) for v in curves.values()))
    pad_y = 0.08 * max(y_max - y_min, 1e-3)
    y_min -= pad_y
    y_max += pad_y

    W, H = 960, 460
    ML, MR, MT, MB = 76, 24, 42, 54
    PW, PH = W - ML - MR, H - MT - MB

    def sx(x: float) -> float:
        return ML + (x - x_min) / max(x_max - x_min, 1e-6) * PW

    def sy(y: float) -> float:
        return MT + (1.0 - (y - y_min) / max(y_max - y_min, 1e-6)) * PH

    styles = {
        "Overall_EqualDomain_10seed": ("#d62728", "", 2.8),
        "Overall_EqualDomain_Deploy": ("#8c1515", "6,3", 2.0),
        "Music_Blind5_10seed": ("#1f77b4", "", 2.2),
        "Env_Blind5_10seed": ("#2ca02c", "", 2.2),
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{W/2:.1f}" y="26" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#222">{title}</text>',
        f'<rect x="{ML}" y="{MT}" width="{PW}" height="{PH}" fill="none" stroke="#cccccc" stroke-width="1"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        lines.append(f'<line x1="{ML}" y1="{yp:.1f}" x2="{ML+PW}" y2="{yp:.1f}" stroke="#eeeeee" stroke-width="1"/>')
        lines.append(f'<text x="{ML-8}" y="{yp+4:.1f}" text-anchor="end" font-size="11" fill="#555">{yv:+.2f}</text>')
    tick_step = 10 if (x_max - x_min) > 30 else 5
    for tv in range(int(math.ceil(x_min / tick_step) * tick_step), int(x_max) + 1, tick_step):
        xp = sx(float(tv))
        lines.append(f'<line x1="{xp:.1f}" y1="{MT}" x2="{xp:.1f}" y2="{MT+PH}" stroke="#eeeeee" stroke-width="1"/>')
        lines.append(f'<text x="{xp:.1f}" y="{MT+PH+18}" text-anchor="middle" font-size="11" fill="#555">{tv}s</text>')
    lines.append(f'<line x1="{ML}" y1="{sy(0.0):.1f}" x2="{ML+PW}" y2="{sy(0.0):.1f}" stroke="#888888" stroke-width="1.1"/>')
    for vx, vlbl in vlines:
        if x_min <= vx <= x_max:
            lines.append(f'<line x1="{sx(vx):.1f}" y1="{MT}" x2="{sx(vx):.1f}" y2="{MT+PH}" stroke="#444444" stroke-dasharray="4,3" stroke-width="1.3"/>')
            lines.append(f'<text x="{sx(vx)+4:.1f}" y="{MT+16}" font-size="10.5" fill="#333">{vlbl}</text>')

    step = 2 if n > 400 else 1
    for label, arr in curves.items():
        col, dash, lw = styles[label]
        pts = " ".join(f"{sx(float(xs[i])):.1f},{sy(float(arr[i])):.1f}" for i in range(0, n, step))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{lw}"{da} points="{pts}"/>')

    lx, ly = ML + 14, MT + 28
    lines.append(f'<rect x="{lx}" y="{ly}" width="265" height="{len(curves)*20+10}" fill="#ffffff" fill-opacity="0.90" stroke="#dddddd"/>')
    for idx, (label, arr) in enumerate(curves.items()):
        col, dash, lw = styles[label]
        yy = ly + 16 + idx * 20
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx+8}" y1="{yy-4}" x2="{lx+34}" y2="{yy-4}" stroke="{col}" stroke-width="{lw}"{da}/>')
        lines.append(f'<text x="{lx+40}" y="{yy}" font-size="11" fill="#222">{label} ({arr[n-1]:+.3f})</text>')

    lines.append(f'<text x="{ML+PW/2:.1f}" y="{H-12}" text-anchor="middle" font-size="12" fill="#222">{xlabel}</text>')
    lines.append(f'<text x="18" y="{MT+PH/2:.1f}" text-anchor="middle" font-size="12" fill="#222" transform="rotate(-90 18 {MT+PH/2:.1f})">Cumulative MSE savings A - C (higher = C better)</text>')
    lines.append("</svg>")
    out_svg.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    tracemalloc.start()
    assert MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}! Run fetch_s84_formal_sources.py first."
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mus_src = man["music_sources"]
    env_src = man["env_sources"]
    assert len(mus_src) == 52 and len(env_src) == 52

    mus_splits = build_split_combos(mus_src, "s84_music")
    env_splits = build_split_combos(env_src, "s84_env")

    code_hashes = {
        **code_digests(),
        "audit_s77_online_rls.py": hashlib.sha256((ROOT / "audit_s77_online_rls.py").read_bytes()).hexdigest()[:16],
        "audit_s82_evo_dryrun.py": hashlib.sha256((ROOT / "audit_s82_evo_dryrun.py").read_bytes()).hexdigest()[:16],
        "audit_s84_formal_evo.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "verify_s84_deploy_clean_e2e.py": hashlib.sha256((ROOT / "verify_s84_deploy_clean_e2e.py").read_bytes()).hexdigest()[:16],
    }

    # 1) Write complete protocol lock BEFORE any TSL/RLS scoring (§84.3 #1)!
    lock = {
        "protocol_version": "s84_formal_5_3_5_evo_blind_v1",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "code_sha256_prefix": code_hashes,
        "splits_disjoint_4tuples": {"music": mus_splits, "env": env_splits},
        "rls_config": {
            "features": list(RLS_FEAT_NAMES),
            "l2_reg": L2_REG,
            "scale_floor": SCALE_FLOOR,
            "scale_win": SCALE_WIN,
            "feat_clip": FEAT_CLIP,
            "target_clip": TARGET_CLIP,
            "min_evid": MIN_EVID,
            "forgetting_factor": 1.0,
            "hysteresis": False,
        },
        "evo_protocol": {
            "seeds": list(SEEDS),
            "budget_per_arm_per_seed": TOTAL_BUDGET,
            "pop_init": POP_INIT,
            "elites": N_ELITES,
            "offspring": N_OFFSPRING,
            "gens": N_GENS,
            "r_bounds": [0.0, 8.0],
            "x_bounds": [0.0, round(X_MAX, 6)],
            "dir_mut_std": DIR_MUT_STD,
            "x_mut_std": X_MUT_STD,
            "val_top_k": 4,
            "deploy_tiebreak": "lowest evo_val_obj -> smallest seed -> earliest cid",
        },
        "primary_rule_s84_3": "A - C (equal-domain full-life MSE reduction on evo_blind 5+5 combos); supported iff overall_mean > 0, total_wins >= 6/10, leave_max_positive_combo_reweighted > 0, and >= 6/10 seeds overall positive.",
        "sealed_and_retired": ["cc0_music_8_test_tracks", "B1_evolution", "s72_retired", "s76_retired", "s80_retired"],
    }
    LOCK_OUT.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LOCKED] Written {LOCK_OUT} BEFORE loading any audio for scoring.", flush=True)

    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    # 2) PHASE A: Load & cache ONLY evo_train (40 streams) and evo_val (24 streams)!
    #    evo_blind audio is NOT touched until ALL 30 finalists + s84_deploy_theta0.json are frozen on disk!
    t_tv0 = time.perf_counter()
    train_music = cache_split_combos(chain, [e for e in mus_src if e["split"] == "evo_train"], mus_splits["evo_train"])
    train_env = cache_split_combos(chain, [e for e in env_src if e["split"] == "evo_train"], env_splits["evo_train"])
    val_music = cache_split_combos(chain, [e for e in mus_src if e["split"] == "evo_val"], mus_splits["evo_val"])
    val_env = cache_split_combos(chain, [e for e in env_src if e["split"] == "evo_val"], env_splits["evo_val"])
    tv_cache_sec = round(time.perf_counter() - t_tv0, 2)
    print(f"[PHASE A] Cached evo_train (40 streams) + evo_val (24 streams) in {tv_cache_sec}s (evo_blind untouched).", flush=True)

    # 3) Run 10 seeds x B/C/D x 400 evals on evo_train -> freeze top-4 -> select 1 winner per arm per seed on evo_val
    t_evo0 = time.perf_counter()
    seed_finalists = []
    for sd in SEEDS:
        res = run_seed_train_and_val(sd, train_music, train_env, val_music, val_env)
        seed_finalists.append(res)
        print(
            f"  [seed {sd}] val_obj: B={res['B']['val_obj']:.6f} | C={res['C']['val_obj']:.6f}(r={res['C']['r']:.3f}) "
            f"| C_frz={res['C_frozen']['val_obj']:.6f} | D={res['D']['val_obj']:.6f}(r={res['D']['r']:.3f})",
            flush=True,
        )
    evo_sec = round(time.perf_counter() - t_evo0, 2)
    print(f"[PHASE A DONE] 10 seeds evolved & val-selected in {evo_sec}s.", flush=True)

    # Select SINGLE deployment theta_0 purely on evo_val (tie-break: smaller seed -> earlier cid)
    deploy_seed_rec = min(seed_finalists, key=lambda r: (r["C"]["val_obj"], r["seed"], r["C"]["cid"]))
    deploy_theta = np.asarray(deploy_seed_rec["C"]["theta"], dtype=np.float64)
    deploy_r = float(deploy_seed_rec["C"]["r"])
    deploy_u = (deploy_theta / max(deploy_r, 1e-12)).tolist()

    # Freeze ALL 30 finalists AND deployment artifact BEFORE touching evo_blind!
    FINALISTS_OUT.write_text(json.dumps({"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed_finalists": seed_finalists}, indent=2, ensure_ascii=False), encoding="utf-8")
    deploy_payload = {
        "deploy_version": "s84_formal_deploy_theta0_v1",
        "frozen_before_blind_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_on": "evo_val (3 music + 3 env disjoint 4-tuples, ZERO blind peeking)",
        "selected_seed": int(deploy_seed_rec["seed"]),
        "selected_cid": int(deploy_seed_rec["C"]["cid"]),
        "evo_train_obj": float(deploy_seed_rec["C"]["train_obj"]),
        "evo_val_obj": float(deploy_seed_rec["C"]["val_obj"]),
        "feature_names": list(RLS_FEAT_NAMES),
        "r": deploy_r,
        "u": [float(x) for x in deploy_u],
        "theta_0": [float(x) for x in deploy_theta],
        "rls_config": lock["rls_config"],
        "code_sha256_prefix": code_hashes,
    }
    DEPLOY_OUT.write_text(json.dumps(deploy_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FROZEN BEFORE BLIND] Saved {DEPLOY_OUT} (seed={deploy_payload['selected_seed']}, r={deploy_r:.4f}, val={deploy_payload['evo_val_obj']:.6f})", flush=True)

    # 4) PHASE B: ONLY NOW load & cache evo_blind (5 music combos + 5 env combos = 40 streams) and evaluate ONCE!
    t_b0 = time.perf_counter()
    blind_music = cache_split_combos(chain, [e for e in mus_src if e["split"] == "evo_blind"], mus_splits["evo_blind"])
    blind_env = cache_split_combos(chain, [e for e in env_src if e["split"] == "evo_blind"], env_splits["evo_blind"])
    blind_cache_sec = round(time.perf_counter() - t_b0, 2)
    print(f"[PHASE B] Cached evo_blind (40 streams) in {blind_cache_sec}s. Executing single-shot blind scoring...", flush=True)

    blind_by_dom = {"music": blind_music, "env": blind_env}

    # Evaluate baselines: original 5C (base), W10+saved, Arm A (ZeroPrior+Online)
    zero_th = np.zeros(RLS_DIM, dtype=np.float64)
    base_mse_by_dom: dict[str, list[float]] = {}
    w10_mse_by_dom: dict[str, list[float]] = {}
    armA_evals: dict[str, list[dict]] = {}
    deployC_evals: dict[str, list[dict]] = {}

    for dom, c_list in blind_by_dom.items():
        base_mse_by_dom[dom] = [float(np.mean([c["streams"][sk]["mse_base_life"] for sk in ("AA", "AC", "CA", "CC")])) for c in c_list]
        w10_mse_by_dom[dom] = [float(np.mean([c["streams"][sk]["mse_w10_life"] for sk in ("AA", "AC", "CA", "CC")])) for c in c_list]
        armA_evals[dom] = [eval_arm_on_blind_combo(c, zero_th, mode="online") for c in c_list]
        deployC_evals[dom] = [eval_arm_on_blind_combo(c, deploy_theta, mode="online") for c in c_list]

    # Evaluate all 10 seeds of B, C, C_frozen, D on all 10 blind combos
    arm_seed_evals: dict[str, dict[str, list[list[dict]]]] = {
        ak: {dom: [[None] * len(SEEDS) for _ in range(5)] for dom in ("music", "env")}
        for ak in ("B", "C", "C_frozen", "D")
    }
    for si, sr in enumerate(seed_finalists):
        for ak, md in (("B", "static"), ("C", "online"), ("C_frozen", "static"), ("D", "online")):
            th = np.asarray(sr[ak]["theta"], dtype=np.float64)
            for dom, c_list in blind_by_dom.items():
                for ci, c in enumerate(c_list):
                    arm_seed_evals[ak][dom][ci][si] = eval_arm_on_blind_combo(c, th, mode=md)

    # Helper to extract [dom][combo_idx][seed_idx] matrices
    def extract_mat(arm_name: str, field: str = "mse_life") -> dict[str, list[list[float]]]:
        if arm_name == "base":
            return {dom: [[base_mse_by_dom[dom][ci]] * len(SEEDS) for ci in range(5)] for dom in ("music", "env")}
        if arm_name == "W10_plus_saved":
            return {dom: [[w10_mse_by_dom[dom][ci]] * len(SEEDS) for ci in range(5)] for dom in ("music", "env")}
        if arm_name == "A":
            return {dom: [[armA_evals[dom][ci][field]] * len(SEEDS) for ci in range(5)] for dom in ("music", "env")}
        if arm_name == "deploy_C":
            return {dom: [[deployC_evals[dom][ci][field]] * len(SEEDS) for ci in range(5)] for dom in ("music", "env")}
        return {dom: [[arm_seed_evals[arm_name][dom][ci][si][field] for si in range(len(SEEDS))] for ci in range(5)] for dom in ("music", "env")}

    mat_base = extract_mat("base")
    mat_w10 = extract_mat("W10_plus_saved")
    mat_A = extract_mat("A")
    mat_B = extract_mat("B")
    mat_C = extract_mat("C")
    mat_Cf = extract_mat("C_frozen")
    mat_D = extract_mat("D")
    mat_dep = extract_mat("deploy_C")

    # Full paired comparisons on evo_blind (§84.3 #3)
    paired_comparisons = {
        "PRIMARY_A_minus_C_10seed": summarize_paired_comparison(mat_A, mat_C),
        "PRIMARY_A_minus_DeployC": summarize_paired_comparison(mat_A, mat_dep),
        "Cfrozen_minus_C_10seed": summarize_paired_comparison(mat_Cf, mat_C),
        "B_minus_C_10seed": summarize_paired_comparison(mat_B, mat_C),
        "D_minus_C_10seed": summarize_paired_comparison(mat_D, mat_C),
        "W10plus_minus_C_10seed": summarize_paired_comparison(mat_w10, mat_C),
        "Base_minus_C_10seed": summarize_paired_comparison(mat_base, mat_C),
        "Base_minus_DeployC": summarize_paired_comparison(mat_base, mat_dep),
    }

    # Exact per-arm blind summary (mean, pop std, median across 10 seeds!)
    def arm_blind_summary(mat: dict[str, list[list[float]]], eval_grid: dict | None = None) -> dict:
        seed_mus = [float(np.mean([mat["music"][ci][si] for ci in range(5)])) for si in range(len(SEEDS))]
        seed_env = [float(np.mean([mat["env"][ci][si] for ci in range(5)])) for si in range(len(SEEDS))]
        seed_eq = [0.5 * (a + b) for a, b in zip(seed_mus, seed_env)]
        sw_m = float(np.mean([[eval_grid["music"][ci][si]["mean_switches"] for si in range(len(SEEDS))] for ci in range(5)])) if eval_grid else None
        sw_e = float(np.mean([[eval_grid["env"][ci][si]["mean_switches"] for si in range(len(SEEDS))] for ci in range(5)])) if eval_grid else None
        return {
            "music_mean": round(float(np.mean(seed_mus)), 6),
            "env_mean": round(float(np.mean(seed_env)), 6),
            "equal_domain_mean": round(float(np.mean(seed_eq)), 6),
            "equal_domain_pop_std": round(float(np.std(seed_eq, ddof=0)), 6),
            "equal_domain_median": round(float(np.median(seed_eq)), 6),
            "per_seed_equal_domain": [round(v, 6) for v in seed_eq],
            "mean_switches_music": round(sw_m, 2) if sw_m is not None else None,
            "mean_switches_env": round(sw_e, 2) if sw_e is not None else None,
        }

    arm_summaries = {
        "original_5C": arm_blind_summary(mat_base),
        "W10_plus_saved": arm_blind_summary(mat_w10),
        "A_ZeroPrior_Online": {
            **arm_blind_summary(mat_A),
            "mean_switches_music": round(float(np.mean([armA_evals["music"][ci]["mean_switches"] for ci in range(5)])), 2),
            "mean_switches_env": round(float(np.mean([armA_evals["env"][ci]["mean_switches"] for ci in range(5)])), 2),
        },
        "B_Evolved_Static": arm_blind_summary(mat_B, arm_seed_evals["B"]),
        "C_SamePrior_Frozen": arm_blind_summary(mat_Cf, arm_seed_evals["C_frozen"]),
        "D_RandomSearch_Online": arm_blind_summary(mat_D, arm_seed_evals["D"]),
        "C_Evolved_Prior_Online_10seed": arm_blind_summary(mat_C, arm_seed_evals["C"]),
        "C_Single_Deploy_File": {
            **arm_blind_summary(mat_dep),
            "mean_switches_music": round(float(np.mean([deployC_evals["music"][ci]["mean_switches"] for ci in range(5)])), 2),
            "mean_switches_env": round(float(np.mean([deployC_evals["env"][ci]["mean_switches"] for ci in range(5)])), 2),
        },
    }

    # Conditional windows (NO zero-filling missing streams! Exact coverage reported per §84.2 #1 & §84.3 #4!)
    cond_windows = {}
    for dom in ("music", "env"):
        w_out = {}
        for wk in ("mse_first2s", "mse_after_first2s", "mse_p02", "mse_out_life"):
            a_vals, c10_vals, dep_vals = [], [], []
            n_cov, n_tot = 0, 0
            for ci in range(5):
                for sk in ("AA", "AC", "CA", "CC"):
                    n_tot += 1
                    va = armA_evals[dom][ci]["streams"][sk][wk]
                    if va is None:
                        continue
                    n_cov += 1
                    a_vals.append(va)
                    dep_vals.append(deployC_evals[dom][ci]["streams"][sk][wk])
                    c10_vals.append(float(np.mean([arm_seed_evals["C"][dom][ci][si]["streams"][sk][wk] for si in range(len(SEEDS))])))
            ma, mc, md = float(np.mean(a_vals)), float(np.mean(c10_vals)), float(np.mean(dep_vals))
            w_out[wk] = {
                "coverage": f"{n_cov}/{n_tot}",
                "mse_A": round(ma, 6),
                "mse_C_10seed": round(mc, 6),
                "A_minus_C_10seed": round(ma - mc, 6),
                "rel_red_pct_10seed": round(100.0 * (ma - mc) / ma, 3) if ma > 1e-12 else 0.0,
                "mse_DeployC": round(md, 6),
                "A_minus_DeployC": round(ma - md, 6),
                "rel_red_pct_DeployC": round(100.0 * (ma - md) / ma, 3) if ma > 1e-12 else 0.0,
            }
        cond_windows[dom] = w_out

    # Hierarchically equal-weighted cumulative error-savings curves (MSE_A - MSE_C) (§84.2 #3 & §84.3 #4)
    # 1) From birth (all 40 blind streams, stream -> combo -> domain -> 2-domain)
    min_life_len = min(len(armA_evals[d][ci]["streams"][sk]["mse_out_f"]) for d in ("music", "env") for ci in range(5) for sk in ("AA", "AC", "CA", "CC"))
    birth_curves_10s = {}
    birth_curves_dep = {}
    first_ready_all, a2_rel_all = [], []
    for dom in ("music", "env"):
        c10_combos, dep_combos = [], []
        for ci in range(5):
            s10_list, sdep_list = [], []
            for sk in ("AA", "AC", "CA", "CC"):
                stA = armA_evals[dom][ci]["streams"][sk]
                if stA["first_ready_rel"] is not None:
                    first_ready_all.append(stA["first_ready_rel"])
                a2_rel_all.append(stA["a2_rel"])
                mA = stA["mse_out_f"][:min_life_len]
                mDep = deployC_evals[dom][ci]["streams"][sk]["mse_out_f"][:min_life_len]
                mC10 = np.mean([arm_seed_evals["C"][dom][ci][si]["streams"][sk]["mse_out_f"][:min_life_len] for si in range(len(SEEDS))], axis=0)
                s10_list.append(np.cumsum(mA - mC10))
                sdep_list.append(np.cumsum(mA - mDep))
            c10_combos.append(np.mean(s10_list, axis=0))
            dep_combos.append(np.mean(sdep_list, axis=0))
        birth_curves_10s[dom] = np.mean(c10_combos, axis=0)
        birth_curves_dep[dom] = np.mean(dep_combos, axis=0)

    x_birth = np.arange(min_life_len) * (HOP / float(SR)) + (FIRST_OUTPUT * HOP / float(SR))
    t_fr_mean = float(np.mean(first_ready_all)) * (HOP / float(SR)) + (FIRST_OUTPUT * HOP / float(SR))
    t_a2_mean = float(np.mean(a2_rel_all)) * (HOP / float(SR)) + (FIRST_OUTPUT * HOP / float(SR))
    save_savings_svg(
        {
            "Overall_EqualDomain_10seed": 0.5 * (birth_curves_10s["music"] + birth_curves_10s["env"]),
            "Overall_EqualDomain_Deploy": 0.5 * (birth_curves_dep["music"] + birth_curves_dep["env"]),
            "Music_Blind5_10seed": birth_curves_10s["music"],
            "Env_Blind5_10seed": birth_curves_10s["env"],
        },
        x_birth,
        "Section 84 Formal Blind Test (5+5 Disjoint Combos): Cumulative Savings A - C from Birth",
        "Time from birth (seconds)",
        [(t_fr_mean, f"Mean 1st eligible (~{t_fr_mean:.1f}s)"), (t_a2_mean, f"Return A2 (~{t_a2_mean:.1f}s)")],
        CURVE_BIRTH_SVG,
    )

    # 2) From first eligible opportunity (hierarchically averaged over covered streams, aligned at fr_rel = 0, up to 30s = 750f)
    READY_HORIZON_F = 750  # 30.0s after first eligible opportunity
    ready_curves_10s = {}
    ready_curves_dep = {}
    for dom in ("music", "env"):
        c10_combos, dep_combos = [], []
        for ci in range(5):
            s10_list, sdep_list = [], []
            for sk in ("AA", "AC", "CA", "CC"):
                stA = armA_evals[dom][ci]["streams"][sk]
                fr = stA["first_ready_rel"]
                if fr is None:
                    continue
                mA_tail = stA["mse_out_f"][fr:]
                mDep_tail = deployC_evals[dom][ci]["streams"][sk]["mse_out_f"][fr:]
                mC10_tail = np.mean([arm_seed_evals["C"][dom][ci][si]["streams"][sk]["mse_out_f"][fr:] for si in range(len(SEEDS))], axis=0)
                L = min(READY_HORIZON_F, len(mA_tail))
                c10 = np.cumsum(mA_tail[:L] - mC10_tail[:L])
                cd = np.cumsum(mA_tail[:L] - mDep_tail[:L])
                if L < READY_HORIZON_F:
                    c10 = np.pad(c10, (0, READY_HORIZON_F - L), mode="edge")
                    cd = np.pad(cd, (0, READY_HORIZON_F - L), mode="edge")
                s10_list.append(c10)
                sdep_list.append(cd)
            if s10_list:
                c10_combos.append(np.mean(s10_list, axis=0))
                dep_combos.append(np.mean(sdep_list, axis=0))
        ready_curves_10s[dom] = np.mean(c10_combos, axis=0)
        ready_curves_dep[dom] = np.mean(dep_combos, axis=0)

    x_ready = np.arange(READY_HORIZON_F) * (HOP / float(SR))
    save_savings_svg(
        {
            "Overall_EqualDomain_10seed": 0.5 * (ready_curves_10s["music"] + ready_curves_10s["env"]),
            "Overall_EqualDomain_Deploy": 0.5 * (ready_curves_dep["music"] + ready_curves_dep["env"]),
            "Music_Blind5_10seed": ready_curves_10s["music"],
            "Env_Blind5_10seed": ready_curves_10s["env"],
        },
        x_ready,
        "Section 84 Formal Blind Test: Cumulative Savings A - C Since First Eligible Opportunity",
        "Time since first eligible opportunity (seconds)",
        [(2.0, "First 2.0s")],
        CURVE_READY_SVG,
    )

    # 5) Write SEPARATE unrounded E2E expected verification file (§84.2 #3) and run clean-process WAV verifier!
    e2e_expected = {"streams": {}}
    for dom in ("music", "env"):
        for ci in range(5):
            for sk in ("AA", "AC", "CA", "CC"):
                st = deployC_evals[dom][ci]["streams"][sk]
                e2e_expected["streams"][st["stream_id"]] = {
                    "mse_out_life_unrounded": float(st["mse_out_life"]),
                    "mse_base_life_unrounded": float(st["mse_base_life"]),
                    "chosen_cid_sha256": hashlib.sha256(json.dumps(st["ch_life"]).encode("utf-8")).hexdigest(),
                    "n_life_frames": len(st["ch_life"]),
                }
    E2E_EXPECTED_OUT.write_text(json.dumps(e2e_expected, indent=2), encoding="utf-8")

    e2e_proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_s84_deploy_clean_e2e.py"), str(DEPLOY_OUT), str(E2E_EXPECTED_OUT)],
        capture_output=True, text=True, check=True,
    )
    e2e_res = json.loads(e2e_proc.stdout.strip().splitlines()[-1])
    print(f"[CLEAN-PROCESS BLIND E2E WAV VERIFY PASSED] {e2e_res}", flush=True)

    # Champion radius & behavioral divergence diagnostics for deploy_C on blind streams
    div_zero, div_froz, div_zeroq = [], [], []
    for dom, c_list in blind_by_dom.items():
        for ci, c in enumerate(c_list):
            for sk in ("AA", "AC", "CA", "CC"):
                cs = c["streams"][sk]
                if cs["n_ready_frames"] == 0:
                    continue
                fidx = cs["frame_rel_indices"]
                ch_d = deployC_evals[dom][ci]["streams"][sk]["ch_life"]
                ch_a = armA_evals[dom][ci]["streams"][sk]["ch_life"]
                _, _, ch_f, _ = replay_cached_stream(cs, deploy_theta, mode="static", need_choices=True)
                _, _, ch_q, _ = replay_cached_stream(cs, deploy_theta, mode="zero_q", need_choices=True)
                div_zero.append(float(np.mean([ch_d[int(i)] != ch_a[int(i)] for i in fidx])))
                div_froz.append(float(np.mean([ch_d[int(i)] != ch_f[int(i)] for i in fidx])))
                div_zeroq.append(float(np.mean([ch_d[int(i)] != ch_q[int(i)] for i in fidx])))

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    report = {
        "audit_version": "s84_formal_5_3_5_evo_blind_v1",
        "protocol_lock_sha256": hashlib.sha256(LOCK_OUT.read_bytes()).hexdigest()[:16],
        "deploy_file_sha256": hashlib.sha256(DEPLOY_OUT.read_bytes()).hexdigest()[:16],
        "code_sha256_prefix": code_hashes,
        "runtime_and_memory": {
            "train_val_cache_64_streams_sec": tv_cache_sec,
            "evo_10seeds_train_val_sec": evo_sec,
            "blind_cache_40_streams_sec": blind_cache_sec,
            "peak_python_mem_mb": round(peak_mem_bytes / 1e6, 2),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "clean_process_blind_e2e_verify": e2e_res,
        "deploy_selection_from_val": {
            "selected_seed": deploy_payload["selected_seed"],
            "selected_cid": deploy_payload["selected_cid"],
            "r": round(deploy_r, 5),
            "evo_train_obj": round(deploy_payload["evo_train_obj"], 6),
            "evo_val_obj": round(deploy_payload["evo_val_obj"], 6),
            "blind_divergence_rates": {
                "vs_zero_prior": round(float(np.mean(div_zero)), 4),
                "vs_same_prior_frozen": round(float(np.mean(div_froz)), 4),
                "vs_same_prior_zero_q": round(float(np.mean(div_zeroq)), 4),
            },
        },
        "train_checkpoints_10seed_mean": {
            ak: {str(k): round(float(np.mean([sr["train_checkpoints"][ak][str(k)] for sr in seed_finalists])), 6) for k in (20, 100, 200, 400)}
            for ak in ("B", "C", "D")
        },
        "c_finalist_radii_10seeds": [round(float(sr["C"]["r"]), 4) for sr in seed_finalists],
        "d_finalist_radii_10seeds": [round(float(sr["D"]["r"]), 4) for sr in seed_finalists],
        "blind_arm_summaries": arm_summaries,
        "blind_paired_comparisons": paired_comparisons,
        "blind_conditional_windows_A_vs_C": cond_windows,
        "blind_per_combo_table": {
            dom: [
                {
                    "combo_id": blind_by_dom[dom][ci]["combo_id"],
                    "base": round(base_mse_by_dom[dom][ci], 6),
                    "W10_plus_saved": round(w10_mse_by_dom[dom][ci], 6),
                    "A": round(armA_evals[dom][ci]["mse_life"], 6),
                    "B_10seed": round(float(np.mean(mat_B[dom][ci])), 6),
                    "C_frozen_10seed": round(float(np.mean(mat_Cf[dom][ci])), 6),
                    "D_10seed": round(float(np.mean(mat_D[dom][ci])), 6),
                    "C_10seed": round(float(np.mean(mat_C[dom][ci])), 6),
                    "deploy_C": round(deployC_evals[dom][ci]["mse_life"], 6),
                }
                for ci in range(5)
            ]
            for dom in ("music", "env")
        },
    }
    AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    p_main = paired_comparisons["PRIMARY_A_minus_C_10seed"]
    p_dep = paired_comparisons["PRIMARY_A_minus_DeployC"]
    print(
        f"\n================ FORMAL BLIND VERDICT ================\n"
        f"PRIMARY A - C (10-seed): supported={p_main['s84_3_supported']} | overall={p_main['overall_mean_diff']:+.6f} "
        f"| lmo_reweighted={p_main['overall_lmo_reweighted_diff']:+.6f} | wins={p_main['total_wins_of_10']}/10 | pos_seeds={p_main['pos_seeds_of_10']}/10\n"
        f"  Music: {p_main['domains']['music']['mean_diff']:+.6f} ({p_main['domains']['music']['rel_pct']:+.2f}%, {p_main['domains']['music']['wtl']}, lmo={p_main['domains']['music']['lmo_diff']:+.6f})\n"
        f"  Env  : {p_main['domains']['env']['mean_diff']:+.6f} ({p_main['domains']['env']['rel_pct']:+.2f}%, {p_main['domains']['env']['wtl']}, lmo={p_main['domains']['env']['lmo_diff']:+.6f})\n"
        f"SINGLE DEPLOY FILE (seed {deploy_payload['selected_seed']}): A - DeployC = {p_dep['overall_mean_diff']:+.6f} ({p_dep['total_wins_of_10']}/10, lmo={p_dep['overall_lmo_reweighted_diff']:+.6f})\n"
        f"ALL DONE in {report['runtime_and_memory']['total_elapsed_sec']}s! Saved {AUDIT_OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
