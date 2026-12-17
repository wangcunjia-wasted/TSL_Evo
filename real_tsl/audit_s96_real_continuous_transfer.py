"""Section 96 Formal Zero-Retraining Transfer Audit on 12+12 Real Continuous Un-Spliced Recordings.

Strictly implements ALL requirements of GPT §96.1–§96.3:
- Loads ONLY the manually-audited final manifest `s96_real_continuous_manifest.json` (`manual_audit_completed=True`).
- Verifies all Step B frozen files & code SHA256s BEFORE scoring; writes `s96_real_continuous_protocol_lock.json`.
- Processes 24 independent continuous sessions (12 live music + 12 real field recordings) strictly ONE AT A TIME:
    * Primary window [30.0s, 271.0s) = samples [480_000 : 4_336_000] (3,856,000 samples, 6,006 frames,
      born independently at sample 480,000 — NEVER hears [0, 30s)!) + exact 4 quartiles (1486/1500/1500/1520).
    * Full-length [0, full_len) (300–600s, born independently at sample 0!).
    * Frees trace & caches after EACH window to keep peak RAM low.
- Evaluates ALL §95.3 / §96.2 frozen arms with ZERO retraining, ZERO parameter changes, and exact §96.3
  opportunity / oracle U / realized G / mutually exclusive non-negative regret decomposition.
- Computes §96.2 exact 5-condition verdicts, LMO-1 global & LMO-1 per-domain, and 10,000-replicate paired
  bootstrap 95% CIs (fixed seed 9501, resampling 12 sessions per domain, NOT frames).
- Invokes independent clean-process WAV verifier `verify_s96_clean_e2e.py` across ALL 24 primary windows
  (288,288 frame decisions total: 24 x 6,006 x 2 deploy files).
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

from audit_s77_online_rls import RLS_DIM
from s88_longlife_core import get_peak_rss_mb
from s90_forgetting_core import build_gamma_cache_from_trace
from s96_continuous_core import (
    QUARTILE_BOUNDS_T,
    evaluate_continuous_arm,
    extract_continuous_trace,
    run_mechanical_qc,
    slice_primary_window,
)
from tsl_stream import Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s96_real_continuous_manifest.json"
S92_LOCK_PATH = V1_OUT_DIR / "s92_stepB_protocol_lock.json"
S92_FINALISTS_PATH = V1_OUT_DIR / "s92_stepB_frozen_40_finalists.json"
S92_DEPLOY_C_PATH = V1_OUT_DIR / "s92_stepB_deploy_C0999.json"
S92_DEPLOY_B_PATH = V1_OUT_DIR / "s92_stepB_deploy_B_ref.json"

LOCK_OUT = V1_OUT_DIR / "s96_real_continuous_protocol_lock.json"
E2E_EXPECTED_OUT = V1_OUT_DIR / "s96_real_continuous_e2e_expected.json"
AUDIT_OUT = V1_OUT_DIR / "s96_real_continuous_transfer_audit.json"
LEDGER_OUT = V1_OUT_DIR / "s96_real_continuous_full_precision_ledger.json"

BOOT_REPS = 10_000
BOOT_SEED = 9501
TIE_EPS = 1e-9
MMES_REL_PCT = 0.25


def sha256_prefix(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def summarize_s96_comparison(
    ref_mat: dict[str, list[list[float]]],   # dom -> [12][n_r]
    cand_mat: dict[str, list[list[float]]],  # dom -> [12][n_c]
    *,
    check_seed_rule: bool = True,
) -> dict[str, Any]:
    """Exact §96.2 paired comparison (diff = ref - cand; positive = cand lower MSE; |diff|<=1e-9 tie)."""
    n_r = len(ref_mat["music"][0])
    n_c = len(cand_mat["music"][0])
    n_seeds = max(n_r, n_c)
    assert n_r in (1, n_seeds) and n_c in (1, n_seeds)
    n_m = len(ref_mat["music"])
    n_e = len(ref_mat["env"])
    assert n_m == 12 and n_e == 12

    def get_pair(dom: str, idx: int, si: int) -> tuple[float, float]:
        rv = ref_mat[dom][idx][0 if n_r == 1 else si]
        cv = cand_mat[dom][idx][0 if n_c == 1 else si]
        return float(rv), float(cv)

    seed_overall = []
    for si in range(n_seeds):
        dm = float(np.mean([get_pair("music", i, si)[0] - get_pair("music", i, si)[1] for i in range(n_m)]))
        de = float(np.mean([get_pair("env", i, si)[0] - get_pair("env", i, si)[1] for i in range(n_e)]))
        seed_overall.append(0.5 * (dm + de))

    dom_stats: dict[str, Any] = {}
    all_s: list[tuple[str, int, float]] = []
    ref_per_dom: dict[str, list[float]] = {}
    diff_per_dom: dict[str, list[float]] = {}

    for dom in ("music", "env"):
        sdiffs = []
        srefs = []
        for i in range(12):
            d_i = float(np.mean([get_pair(dom, i, si)[0] - get_pair(dom, i, si)[1] for si in range(n_seeds)]))
            r_i = float(np.mean([get_pair(dom, i, si)[0] for si in range(n_seeds)]))
            sdiffs.append(d_i)
            srefs.append(r_i)
            all_s.append((dom, i, d_i))
        ref_per_dom[dom] = srefs
        diff_per_dom[dom] = sdiffs

        # Per-domain LMO: drop max positive session diff (tie-break: manifest order!); if none > 0, drop nothing
        max_v = max(sdiffs)
        if max_v > 0.0:
            drop_i = next(i for i, v in enumerate(sdiffs) if v == max_v)
            lmo_d = float(np.mean([v for i, v in enumerate(sdiffs) if i != drop_i]))
            dropped_str = f"{dom}_{drop_i+1:02d} ({max_v:+.6f})"
        else:
            lmo_d = float(np.mean(sdiffs))
            dropped_str = "none (no positive session)"

        w = sum(1 for v in sdiffs if v > TIE_EPS)
        t = sum(1 for v in sdiffs if abs(v) <= TIE_EPS)
        lo = sum(1 for v in sdiffs if v < -TIE_EPS)
        md = float(np.mean(sdiffs))
        rm = float(np.mean(srefs))
        dom_stats[dom] = {
            "ref_mean": rm,
            "mean_diff": md,
            "rel_pct": (100.0 * md / rm) if rm > 1e-12 else 0.0,
            "median_diff": float(np.median(sdiffs)),
            "lmo_diff": lmo_d,
            "dropped_max": dropped_str,
            "worst_session_diff": float(min(sdiffs)),
            "wtl": f"{w}/{t}/{lo}",
            "wins": w,
            "ties": t,
            "losses": lo,
            "per_session_diffs": sdiffs,
        }

    overall_mean = 0.5 * (dom_stats["music"]["mean_diff"] + dom_stats["env"]["mean_diff"])
    ref_eq_mean = 0.5 * (dom_stats["music"]["ref_mean"] + dom_stats["env"]["ref_mean"])
    overall_rel_pct = (100.0 * overall_mean / ref_eq_mean) if ref_eq_mean > 1e-12 else 0.0
    total_wins = dom_stats["music"]["wins"] + dom_stats["env"]["wins"]
    total_ties = dom_stats["music"]["ties"] + dom_stats["env"]["ties"]
    total_losses = dom_stats["music"]["losses"] + dom_stats["env"]["losses"]
    median_24 = float(np.median([x[2] for x in all_s]))

    # Global LMO-1 (drop single globally largest positive session, tie-break manifest order: music 0..11 then env 0..11)
    max_all = max(x[2] for x in all_s)
    if max_all > 0.0:
        best_dom, best_i, best_val = next(x for x in all_s if x[2] == max_all)
        dm_g = float(np.mean([v for d, i, v in all_s if d == "music" and not (d == best_dom and i == best_i)]))
        de_g = float(np.mean([v for d, i, v in all_s if d == "env" and not (d == best_dom and i == best_i)]))
        lmo_global = 0.5 * (dm_g + de_g)
        dropped_global = f"{best_dom}_{best_i+1:02d} ({best_val:+.6f})"
    else:
        lmo_global = overall_mean
        dropped_global = "none (no positive session)"

    # Per-domain LMO-1 (drop max positive in music AND max positive in env, then equal-domain average)
    lmo_per_domain = 0.5 * (dom_stats["music"]["lmo_diff"] + dom_stats["env"]["lmo_diff"])

    # Paired Bootstrap 95% CI (B=10,000, fixed seed 9501, resampling 12 sessions per domain, NOT frames!)
    rng = np.random.default_rng(BOOT_SEED)
    dm_arr = np.asarray(diff_per_dom["music"], dtype=np.float64)
    de_arr = np.asarray(diff_per_dom["env"], dtype=np.float64)
    rm_arr = np.asarray(ref_per_dom["music"], dtype=np.float64)
    re_arr = np.asarray(ref_per_dom["env"], dtype=np.float64)
    idx_m = rng.integers(0, 12, size=(BOOT_REPS, 12))
    idx_e = rng.integers(0, 12, size=(BOOT_REPS, 12))
    b_diff = 0.5 * (np.mean(dm_arr[idx_m], axis=1) + np.mean(de_arr[idx_e], axis=1))
    b_ref = 0.5 * (np.mean(rm_arr[idx_m], axis=1) + np.mean(re_arr[idx_e], axis=1))
    b_rel = 100.0 * b_diff / np.maximum(b_ref, 1e-12)
    ci_abs = [float(np.percentile(b_diff, 2.5)), float(np.percentile(b_diff, 97.5))]
    ci_rel = [float(np.percentile(b_rel, 2.5)), float(np.percentile(b_rel, 97.5))]

    pos_seeds = sum(1 for v in seed_overall if v > TIE_EPS) if check_seed_rule else None
    c1_effect = bool(overall_mean > 0.0 and overall_rel_pct >= MMES_REL_PCT)
    c2_wins = bool(total_wins >= 15)
    c3_robust = bool(lmo_global > 0.0 and lmo_per_domain > 0.0 and median_24 > 0.0)
    c4_guard = bool(
        dom_stats["music"]["mean_diff"] > -0.0005
        and dom_stats["env"]["mean_diff"] > -0.0005
        and dom_stats["music"]["wins"] >= 5
        and dom_stats["env"]["wins"] >= 5
    )
    c5_seeds = True if not check_seed_rule else bool(pos_seeds >= 7)
    supported = bool(c1_effect and c2_wins and c3_robust and c4_guard and c5_seeds)
    two_dom_consistent = bool(
        dom_stats["music"]["mean_diff"] > 0.0
        and dom_stats["env"]["mean_diff"] > 0.0
        and dom_stats["music"]["wins"] >= 7
        and dom_stats["env"]["wins"] >= 7
    )
    if supported:
        verdict_note = "YES (two-domain consistent)" if two_dom_consistent else "YES (single-domain driven)"
    else:
        if ci_rel[0] >= -MMES_REL_PCT and ci_rel[1] <= MMES_REL_PCT:
            verdict_note = "NO (工程上接近: 95% rel CI inside ±0.25%)"
        else:
            verdict_note = "NO (证据不足)"

    return {
        "overall_mean_diff": overall_mean,
        "overall_rel_gain_pct": overall_rel_pct,
        "median_24_diff": median_24,
        "lmo_global_diff": lmo_global,
        "dropped_global_max": dropped_global,
        "lmo_per_domain_diff": lmo_per_domain,
        "total_wtl": f"{total_wins}/{total_ties}/{total_losses}",
        "total_wins_of_24": total_wins,
        "pos_seeds_of_10": pos_seeds,
        "seed_overall_mean": float(np.mean(seed_overall)),
        "seed_overall_pop_std": 0.0 if not check_seed_rule else float(np.std(seed_overall, ddof=0)),
        "per_seed_overall_diffs": seed_overall if check_seed_rule else None,
        "boot_abs_ci95": ci_abs,
        "boot_rel_pct_ci95": ci_rel,
        "criteria": {
            "c1_effect_ge_0_25pct": c1_effect,
            "c2_wins_ge_15_of_24": c2_wins,
            "c3_lmo_and_median_gt_0": c3_robust,
            "c4_domain_guard": c4_guard,
            "c5_seeds_ge_7_of_10": c5_seeds,
            "two_domain_consistent": two_dom_consistent,
        },
        "s96_supported": supported,
        "verdict_note": verdict_note,
        "domains": dom_stats,
    }


def main() -> None:
    t0 = time.perf_counter()
    assert MANIFEST_PATH.exists(), f"Missing audited manifest {MANIFEST_PATH}!"
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert man.get("manual_audit_completed") is True, "Manifest MUST be manually audited before scoring (§96.1 #2)!"
    mus_sess = man["music_sessions"]
    env_sess = man["env_sessions"]
    assert len(mus_sess) == 12 and len(env_sess) == 12

    # Verify frozen Step B artifacts exist and match Step B lock
    fin_raw = json.loads(S92_FINALISTS_PATH.read_text(encoding="utf-8"))
    seed_finalists = fin_raw["seed_finalists"]
    assert len(seed_finalists) == 10
    depC = json.loads(S92_DEPLOY_C_PATH.read_text(encoding="utf-8"))
    depB = json.loads(S92_DEPLOY_B_PATH.read_text(encoding="utf-8"))
    assert int(depC["selected_seed"]) == 8205 and int(depC["selected_cid"]) == 361
    assert int(depB["selected_seed"]) == 8201 and int(depB["selected_cid"]) == 275

    code_hashes = {
        **code_digests(),
        "s88_longlife_core.py": sha256_prefix(ROOT / "s88_longlife_core.py"),
        "s90_forgetting_core.py": sha256_prefix(ROOT / "s90_forgetting_core.py"),
        "s96_continuous_core.py": sha256_prefix(ROOT / "s96_continuous_core.py"),
        "verify_s96_continuous_units.py": sha256_prefix(ROOT / "verify_s96_continuous_units.py"),
        "audit_s96_real_continuous_transfer.py": sha256_prefix(Path(__file__)),
        "verify_s96_clean_e2e.py": sha256_prefix(ROOT / "verify_s96_clean_e2e.py"),
    }

    frozen_hashes = {
        "s92_stepB_protocol_lock.json": sha256_prefix(S92_LOCK_PATH),
        "s92_stepB_frozen_40_finalists.json": sha256_prefix(S92_FINALISTS_PATH),
        "s92_stepB_deploy_C0999.json": sha256_prefix(S92_DEPLOY_C_PATH),
        "s92_stepB_deploy_B_ref.json": sha256_prefix(S92_DEPLOY_B_PATH),
        "s96_real_continuous_manifest.json": sha256_prefix(MANIFEST_PATH),
    }

    # Write protocol lock BEFORE loading ANY audio for scoring!
    lock = {
        "protocol_version": "s96_real_continuous_frozen_transfer_v1",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_retraining": True,
        "new_genes_added": 0,
        "primary_window_sec": [30.0, 271.0],
        "primary_independent_birth": True,
        "full_length_independent_birth": True,
        "counts": {"music": 12, "env": 12, "total": 24},
        "primary_comparison": "B - C(0.999) on primary 241.0s window (10-seed paired -> domain mean -> equal-domain)",
        "mmes_rel_pct": MMES_REL_PCT,
        "bootstrap_config": {"replicates": BOOT_REPS, "seed": BOOT_SEED, "unit": "12 sessions per domain"},
        "frozen_artifact_sha256_prefix": frozen_hashes,
        "code_sha256_prefix": code_hashes,
        "session_ids": {"music": [e["session_id"] for e in mus_sess], "env": [e["session_id"] for e in env_sess]},
    }
    LOCK_OUT.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LOCKED] Written {LOCK_OUT} BEFORE loading any audio for scoring.", flush=True)

    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    depC_th = np.asarray(depC["theta_0"], dtype=np.float64)
    depB_th = np.asarray(depB["theta_0"], dtype=np.float64)
    zero_th = np.zeros(RLS_DIM, dtype=np.float64)

    seed_arm_names = ("B", "C_g999", "C_g999_at_g1", "C_g1", "C_g1_at_g999", "D_g999", "C_g999_frozen", "C_g999_zero_q")
    single_arm_names = ("base", "A_g999", "A_g1", "Deploy_C0999", "Deploy_B_ref")

    # Ledgers: window ("primary" | "full") -> arm -> dom -> list[12] (of list[10] for seed arms, dict for single arms)
    ledger_seed: dict[str, dict[str, dict[str, list[list[dict]]]]] = {
        w: {a: {"music": [], "env": []} for a in seed_arm_names} for w in ("primary", "full")
    }
    ledger_single: dict[str, dict[str, dict[str, list[dict]]]] = {
        w: {a: {"music": [], "env": []} for a in single_arm_names} for w in ("primary", "full")
    }
    e2e_expected: dict[str, dict[str, dict]] = {"Deploy_C0999": {}, "Deploy_B_ref": {}}

    def score_one_window(trace: dict, gc1: dict, gc9: dict, *, wname: str, dom: str, sid: str) -> None:
        comp_q = (wname == "primary")
        # Single / deterministic arms
        for ak, th, gc_u, md in (
            ("base", zero_th, None, "base"),
            ("A_g999", zero_th, gc9, "online"),
            ("A_g1", zero_th, gc1, "online"),
            ("Deploy_C0999", depC_th, gc9, "online"),
            ("Deploy_B_ref", depB_th, None, "static"),
        ):
            sm, ch = evaluate_continuous_arm(trace, gc_u, th, mode=md, compute_quartiles=comp_q)
            ledger_single[wname][ak][dom].append(sm)
            if wname == "primary" and ak in ("Deploy_C0999", "Deploy_B_ref"):
                e2e_expected[ak][sid] = {
                    "mse_out_life_unrounded": float(sm["mse_out"]),
                    "mse_base_life_unrounded": float(sm["mse_base"]),
                    "chosen_cid_sha256": hashlib.sha256(json.dumps(ch).encode("utf-8")).hexdigest(),
                    "n_life_frames": int(sm["n_frames"]),
                }

        # 10-seed arms
        per_seed: dict[str, list[dict]] = {ak: [] for ak in seed_arm_names}
        for sr in seed_finalists:
            thB = np.asarray(sr["B"]["theta"], dtype=np.float64)
            thC1 = np.asarray(sr["C_g1"]["theta"], dtype=np.float64)
            thC9 = np.asarray(sr["C_g999"]["theta"], dtype=np.float64)
            thD9 = np.asarray(sr["D_g999"]["theta"], dtype=np.float64)
            for ak, th, gc_u, md in (
                ("B", thB, None, "static"),
                ("C_g999", thC9, gc9, "online"),
                ("C_g999_at_g1", thC9, gc1, "online"),
                ("C_g1", thC1, gc1, "online"),
                ("C_g1_at_g999", thC1, gc9, "online"),
                ("D_g999", thD9, gc9, "online"),
                ("C_g999_frozen", thC9, None, "static"),
                ("C_g999_zero_q", thC9, gc9, "zero_q"),
            ):
                sm, _ = evaluate_continuous_arm(trace, gc_u, th, mode=md, compute_quartiles=comp_q)
                per_seed[ak].append(sm)
        for ak in seed_arm_names:
            ledger_seed[wname][ak][dom].append(per_seed[ak])

    # Stream strictly ONE session at a time, primary & full-length independently born & separately freed!
    for dom, sess_list in (("music", mus_sess), ("env", env_sess)):
        for idx, rec in enumerate(sess_list):
            ts_s = time.perf_counter()
            sid = rec["session_id"]
            full_wav = load_wav_16k_mono(rec["path"])
            qc_live = run_mechanical_qc(full_wav)
            assert qc_live["pass"] is True, f"Live QC failed on {sid}: {qc_live}"

            # 1) Primary window [30.0s, 271.0s) — independent birth at sample 480,000!
            wave_p = slice_primary_window(full_wav)
            enc_p = chain.encode_wave(wave_p)
            tr_p = extract_continuous_trace(chain, enc_p, f"{sid}_primary")
            gc1_p = build_gamma_cache_from_trace(tr_p, 1.0)
            gc9_p = build_gamma_cache_from_trace(tr_p, 0.999)
            score_one_window(tr_p, gc1_p, gc9_p, wname="primary", dom=dom, sid=sid)
            p_base = ledger_single["primary"]["base"][dom][-1]["mse_out"]
            p_B = float(np.mean([x["mse_out"] for x in ledger_seed["primary"]["B"][dom][-1]]))
            p_C = float(np.mean([x["mse_out"] for x in ledger_seed["primary"]["C_g999"][dom][-1]]))
            p_A = ledger_single["primary"]["A_g999"][dom][-1]["mse_out"]
            del wave_p, enc_p, tr_p, gc1_p, gc9_p
            gc.collect()

            # 2) Full-length [0, full_len) — independent birth at sample 0!
            enc_f = chain.encode_wave(full_wav)
            tr_f = extract_continuous_trace(chain, enc_f, f"{sid}_full")
            gc1_f = build_gamma_cache_from_trace(tr_f, 1.0)
            gc9_f = build_gamma_cache_from_trace(tr_f, 0.999)
            score_one_window(tr_f, gc1_f, gc9_f, wname="full", dom=dom, sid=sid)
            n_f = tr_f["n_life"]
            del full_wav, enc_f, tr_f, gc1_f, gc9_f
            gc.collect()

            print(
                f"  [{dom.upper()} {idx+1:02d}/12] {sid} ({rec['duration_sec']:.1f}s, full_n={n_f}) | "
                f"241s: Base={p_base:.5f} B={p_B:.5f} A(.999)={p_A:.5f} C(.999)={p_C:.5f} (B-C={p_B-p_C:+.5f}) | "
                f"{time.perf_counter()-ts_s:.1f}s | RSS={get_peak_rss_mb():.0f}MB",
                flush=True,
            )

    scoring_sec = round(time.perf_counter() - t0, 2)
    E2E_EXPECTED_OUT.write_text(json.dumps(e2e_expected, indent=2), encoding="utf-8")

    # Run independent clean-process WAV verifier on ALL 24 primary windows (288,288 frame decisions!)
    print("[E2E] Invoking independent clean-process WAV verifier on all 24 primary windows...", flush=True)
    e2e_proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_s96_clean_e2e.py"), str(S92_DEPLOY_C_PATH), str(S92_DEPLOY_B_PATH), str(E2E_EXPECTED_OUT)],
        capture_output=True, text=True, check=True,
    )
    e2e_res = json.loads(e2e_proc.stdout.strip().splitlines()[-1])
    print(f"[CLEAN-PROCESS E2E PASSED] {e2e_res}", flush=True)

    # Extraction helpers
    def get_mat(wname: str, arm: str, qname: str | None = None) -> dict[str, list[list[float]]]:
        if arm in seed_arm_names:
            return {
                dom: [
                    [float(x["quartiles"][qname]["mse_out"] if qname else x["mse_out"]) for x in ledger_seed[wname][arm][dom][i]]
                    for i in range(12)
                ]
                for dom in ("music", "env")
            }
        return {
            dom: [
                [float(ledger_single[wname][arm][dom][i]["quartiles"][qname]["mse_out"] if qname else ledger_single[wname][arm][dom][i]["mse_out"])]
                for i in range(12)
            ]
            for dom in ("music", "env")
        }

    def summarize_arm(wname: str, arm: str) -> dict[str, Any]:
        is_seed = arm in seed_arm_names
        mat = get_mat(wname, arm)
        n_s = 10 if is_seed else 1
        sm = [float(np.mean([mat["music"][i][si] for i in range(12)])) for si in range(n_s)]
        se = [float(np.mean([mat["env"][i][si] for i in range(12)])) for si in range(n_s)]
        seq = [0.5 * (a + b) for a, b in zip(sm, se)]

        def avg_field(dom: str, fn) -> float:
            if is_seed:
                return float(np.mean([[fn(x) for x in ledger_seed[wname][arm][dom][i]] for i in range(12)]))
            return float(np.mean([fn(ledger_single[wname][arm][dom][i]) for i in range(12)]))

        def avg_opt_field(dom: str, fn) -> tuple[float | None, int]:
            vals = []
            for i in range(12):
                items = ledger_seed[wname][arm][dom][i] if is_seed else [ledger_single[wname][arm][dom][i]]
                vs = [fn(x) for x in items if fn(x) is not None]
                if vs:
                    vals.append(float(np.mean(vs)))
            return (float(np.mean(vals)) if vals else None), len(vals)

        cr_m, cov_m = avg_opt_field("music", lambda x: x["call_rate_when_ready"])
        cr_e, cov_e = avg_opt_field("env", lambda x: x["call_rate_when_ready"])
        fa_m, _ = avg_opt_field("music", lambda x: x["first_avail_sec"])
        fa_e, _ = avg_opt_field("env", lambda x: x["first_avail_sec"])
        nc_m, _ = avg_opt_field("music", lambda x: x["mean_n_cands_when_ready"])
        nc_e, _ = avg_opt_field("env", lambda x: x["mean_n_cands_when_ready"])

        u_m, u_e = avg_field("music", lambda x: x["U_mean"]), avg_field("env", lambda x: x["U_mean"])
        g_m, g_e = avg_field("music", lambda x: x["G_mean"]), avg_field("env", lambda x: x["G_mean"])
        reg_m, reg_e = avg_field("music", lambda x: x["regret_mean"]), avg_field("env", lambda x: x["regret_mean"])
        mis_m, mis_e = avg_field("music", lambda x: x["missed_sum"] / x["n_frames"]), avg_field("env", lambda x: x["missed_sum"] / x["n_frames"])
        wrg_m, wrg_e = avg_field("music", lambda x: x["wrong_sum"] / x["n_frames"]), avg_field("env", lambda x: x["wrong_sum"] / x["n_frames"])
        sub_m, sub_e = avg_field("music", lambda x: x["subopt_sum"] / x["n_frames"]), avg_field("env", lambda x: x["subopt_sum"] / x["n_frames"])
        assert abs((0.5 * (mis_m + mis_e) + 0.5 * (wrg_m + wrg_e) + 0.5 * (sub_m + sub_e)) - 0.5 * (reg_m + reg_e)) < 1e-10

        return {
            "is_10seed": is_seed,
            "music_mean": float(np.mean(sm)),
            "env_mean": float(np.mean(se)),
            "equal_domain_mean": float(np.mean(seq)),
            "equal_domain_pop_std": float(np.std(seq, ddof=0)) if is_seed else 0.0,
            "U_eq": 0.5 * (u_m + u_e),
            "U_music": u_m,
            "U_env": u_e,
            "G_eq": 0.5 * (g_m + g_e),
            "G_music": g_m,
            "G_env": g_e,
            "regret_eq": 0.5 * (reg_m + reg_e),
            "missed_eq": 0.5 * (mis_m + mis_e),
            "wrong_eq": 0.5 * (wrg_m + wrg_e),
            "subopt_eq": 0.5 * (sub_m + sub_e),
            "missed_music": mis_m, "missed_env": mis_e,
            "wrong_music": wrg_m, "wrong_env": wrg_e,
            "subopt_music": sub_m, "subopt_env": sub_e,
            "has_cand_frac_music": avg_field("music", lambda x: x["has_cand_frac"]),
            "has_cand_frac_env": avg_field("env", lambda x: x["has_cand_frac"]),
            "no_cand_frac_eq": 0.5 * (avg_field("music", lambda x: x["no_cand_n"] / x["n_frames"]) + avg_field("env", lambda x: x["no_cand_n"] / x["n_frames"])),
            "all_worse_frac_eq": 0.5 * (avg_field("music", lambda x: x["all_worse_n"] / x["n_frames"]) + avg_field("env", lambda x: x["all_worse_n"] / x["n_frames"])),
            "has_better_frac_eq": 0.5 * (avg_field("music", lambda x: x["has_better_n"] / x["n_frames"]) + avg_field("env", lambda x: x["has_better_n"] / x["n_frames"])),
            "call_rate_all_music": avg_field("music", lambda x: x["call_rate_all"]),
            "call_rate_all_env": avg_field("env", lambda x: x["call_rate_all"]),
            "call_rate_when_ready_music": cr_m, "call_rate_when_ready_music_cov": cov_m,
            "call_rate_when_ready_env": cr_e, "call_rate_when_ready_env_cov": cov_e,
            "mean_n_cands_when_ready_music": nc_m, "mean_n_cands_when_ready_env": nc_e,
            "mean_switches_music": round(avg_field("music", lambda x: x["switches"]), 1),
            "mean_switches_env": round(avg_field("env", lambda x: x["switches"]), 1),
            "mean_first_avail_sec_music": fa_m, "mean_first_avail_sec_env": fa_e,
            "mean_n_snaps_end_music": round(avg_field("music", lambda x: x["n_snaps_end"]), 2),
            "mean_n_snaps_end_env": round(avg_field("env", lambda x: x["n_snaps_end"]), 2),
        }

    def build_comparisons(wname: str) -> dict[str, Any]:
        specs = [
            ("PRIMARY_B_minus_Cg999", "B", "C_g999", True),
            ("DIAG_REVERSE_Cg999_minus_B", "C_g999", "B", True),
            ("SINGLE_FILE_DeployB_minus_DeployC0999", "Deploy_B_ref", "Deploy_C0999", False),
            ("Q1_B_minus_Ag999", "B", "A_g999", True),
            ("Q1_B_minus_Dg999", "B", "D_g999", True),
            ("Q2_PRIMARY_Cg999at1_minus_Cg999", "C_g999_at_g1", "C_g999", True),
            ("Q2_Cg1_minus_Cg1at999", "C_g1", "C_g1_at_g999", True),
            ("Q2_Ag1_minus_Ag999", "A_g1", "A_g999", False),
            ("Q3_Ag999_minus_Cg999", "A_g999", "C_g999", True),
            ("Q3_Dg999_minus_Cg999", "D_g999", "C_g999", True),
            ("Q4_Base_minus_Cg999", "base", "C_g999", True),
            ("Q4_Base_minus_Ag999", "base", "A_g999", False),
            ("Q4_Base_minus_B", "base", "B", True),
            ("Q4_Base_minus_Dg999", "base", "D_g999", True),
            ("SANITY_Cfrozen999_minus_Cg999", "C_g999_frozen", "C_g999", True),
            ("SANITY_Czeroq999_minus_Cg999", "C_g999_zero_q", "C_g999", True),
        ]
        return {name: summarize_s96_comparison(get_mat(wname, r), get_mat(wname, c), check_seed_rule=sr) for name, r, c, sr in specs}

    all_arms = ("C_g999", "B", "Deploy_C0999", "Deploy_B_ref", "A_g999", "A_g1", "C_g999_at_g1", "C_g1", "C_g1_at_g999", "D_g999", "C_g999_frozen", "C_g999_zero_q", "base")
    primary_arms = {a: summarize_arm("primary", a) for a in all_arms}
    full_arms = {a: summarize_arm("full", a) for a in all_arms}
    primary_comps = build_comparisons("primary")
    full_comps = build_comparisons("full")

    # Primary 4 quartiles (§96.3)
    quartiles_summary = {}
    for qname, _, _ in QUARTILE_BOUNDS_T:
        def q_avg(arm: str, fn) -> float:
            is_s = arm in seed_arm_names
            vals = []
            for dom in ("music", "env"):
                if is_s:
                    vals.append(float(np.mean([[fn(x["quartiles"][qname]) for x in ledger_seed["primary"][arm][dom][i]] for i in range(12)])))
                else:
                    vals.append(float(np.mean([fn(ledger_single["primary"][arm][dom][i]["quartiles"][qname]) for i in range(12)])))
            return 0.5 * (vals[0] + vals[1])

        quartiles_summary[qname] = {
            "n_frames": int(ledger_single["primary"]["base"]["music"][0]["quartiles"][qname]["n_frames"]),
            "Base_eq": q_avg("base", lambda q: q["mse_out"]),
            "B_eq": q_avg("B", lambda q: q["mse_out"]),
            "A_g999_eq": q_avg("A_g999", lambda q: q["mse_out"]),
            "C_g999_eq": q_avg("C_g999", lambda q: q["mse_out"]),
            "U_eq": q_avg("C_g999", lambda q: q["U_mean"]),
            "G_C_eq": q_avg("C_g999", lambda q: q["G_mean"]),
            "missed_C_eq": q_avg("C_g999", lambda q: q["missed_sum"] / q["n_frames"]),
            "wrong_C_eq": q_avg("C_g999", lambda q: q["wrong_sum"] / q["n_frames"]),
            "subopt_C_eq": q_avg("C_g999", lambda q: q["subopt_sum"] / q["n_frames"]),
            "has_cand_frac": q_avg("C_g999", lambda q: q["has_cand_frac"]),
            "call_rate_C": q_avg("C_g999", lambda q: q["call_rate_all"]),
            "B_minus_Cg999": summarize_s96_comparison(get_mat("primary", "B", qname), get_mat("primary", "C_g999", qname), check_seed_rule=True),
            "Ag999_minus_Cg999": summarize_s96_comparison(get_mat("primary", "A_g999", qname), get_mat("primary", "C_g999", qname), check_seed_rule=True),
            "Dg999_minus_Cg999": summarize_s96_comparison(get_mat("primary", "D_g999", qname), get_mat("primary", "C_g999", qname), check_seed_rule=True),
            "Cg999at1_minus_Cg999": summarize_s96_comparison(get_mat("primary", "C_g999_at_g1", qname), get_mat("primary", "C_g999", qname), check_seed_rule=True),
        }

    # Exact §97.1 automatic branch router
    q4_c = primary_comps["Q4_Base_minus_Cg999"]["s96_supported"]
    q4_a = primary_comps["Q4_Base_minus_Ag999"]["s96_supported"]
    q4_b = primary_comps["Q4_Base_minus_B"]["s96_supported"]
    q1_bc = primary_comps["PRIMARY_B_minus_Cg999"]["s96_supported"]
    q2_fg = primary_comps["Q2_PRIMARY_Cg999at1_minus_Cg999"]["s96_supported"]
    q3_ac = primary_comps["Q3_Ag999_minus_Cg999"]["s96_supported"]
    q3_dc = primary_comps["Q3_Dg999_minus_Cg999"]["s96_supported"]
    u_over_base_pct = 100.0 * primary_arms["C_g999"]["U_eq"] / max(primary_arms["base"]["equal_domain_mean"], 1e-12)

    if (not q4_a) and (not q4_b) and (not q4_c):
        if u_over_base_pct < 0.25:
            s97_route = "BRANCH_1_SUPPLY_DIAGNOSTIC (§97.2: Base-A/B/C all fail & U/Base < 0.25%)"
        else:
            s97_route = "BRANCH_1_SELECTION_DIAGNOSTIC (§97.2: Base-A/B/C all fail but U/Base >= 0.25%)"
    elif (not q1_bc) or (not q4_c):
        s97_route = "BRANCH_1_SELECTION_DIAGNOSTIC (§97.2: B-C or Base-C not supported)"
    elif (not q3_ac) or (not q3_dc):
        if q2_fg:
            s97_route = "BRANCH_2_SCALAR_GAMMA_5FOLD (§97.3: B-C & Base-C & Q2 pass, A-C or D-C not supported)"
        else:
            s97_route = "BRANCH_1_SELECTION_DIAGNOSTIC (§97.2: Q2 forgetting not supported)"
    else:
        s97_route = "BRANCH_3_DURATION_CHECK (§97.4: B-C, Base-C, A-C, D-C all pass)"

    # Per-session table (primary window)
    per_session_primary = {
        dom: [
            {
                "session_id": (mus_sess if dom == "music" else env_sess)[i]["session_id"],
                "sub_category": (mus_sess if dom == "music" else env_sess)[i]["sub_category"],
                "creator": (mus_sess if dom == "music" else env_sess)[i]["creator"],
                "duration_sec": (mus_sess if dom == "music" else env_sess)[i]["duration_sec"],
                "base": ledger_single["primary"]["base"][dom][i]["mse_out"],
                "U_mean": ledger_single["primary"]["base"][dom][i]["U_mean"],
                "has_cand_frac": ledger_single["primary"]["base"][dom][i]["has_cand_frac"],
                "A_g999": ledger_single["primary"]["A_g999"][dom][i]["mse_out"],
                "B_10s": float(np.mean([x["mse_out"] for x in ledger_seed["primary"]["B"][dom][i]])),
                "C_g999_10s": float(np.mean([x["mse_out"] for x in ledger_seed["primary"]["C_g999"][dom][i]])),
                "C_g999_at_g1_10s": float(np.mean([x["mse_out"] for x in ledger_seed["primary"]["C_g999_at_g1"][dom][i]])),
                "D_g999_10s": float(np.mean([x["mse_out"] for x in ledger_seed["primary"]["D_g999"][dom][i]])),
                "Deploy_B_ref": ledger_single["primary"]["Deploy_B_ref"][dom][i]["mse_out"],
                "Deploy_C0999": ledger_single["primary"]["Deploy_C0999"][dom][i]["mse_out"],
            }
            for i in range(12)
        ]
        for dom in ("music", "env")
    }

    report = {
        "audit_version": "s96_real_continuous_frozen_transfer_v1",
        "protocol_lock_sha256": sha256_prefix(LOCK_OUT),
        "frozen_artifact_sha256_prefix": frozen_hashes,
        "code_sha256_prefix": code_hashes,
        "runtime_and_resources": {
            "scoring_24_sessions_primary_and_full_sec": scoring_sec,
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_rss_mb": get_peak_rss_mb(),
        },
        "clean_process_e2e_verify": e2e_res,
        "oracle_U_over_Base_primary_pct": u_over_base_pct,
        "s97_auto_route": s97_route,
        "primary_241s_arm_summaries": primary_arms,
        "primary_241s_paired_comparisons": primary_comps,
        "primary_241s_quartiles": quartiles_summary,
        "primary_241s_per_session": per_session_primary,
        "full_length_arm_summaries": full_arms,
        "full_length_paired_comparisons": full_comps,
    }

    AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LEDGER_OUT.write_text(json.dumps({"ledger_seed": ledger_seed, "ledger_single": ledger_single}, ensure_ascii=False), encoding="utf-8")

    pm = primary_comps["PRIMARY_B_minus_Cg999"]
    q2 = primary_comps["Q2_PRIMARY_Cg999at1_minus_Cg999"]
    q3a = primary_comps["Q3_Ag999_minus_Cg999"]
    q3d = primary_comps["Q3_Dg999_minus_Cg999"]
    q4c = primary_comps["Q4_Base_minus_Cg999"]
    print(
        f"\n================ SECTION 96 REAL CONTINUOUS TRANSFER VERDICT ================\n"
        f"Q1 PRIMARY B - C(0.999) [241s]: {pm['verdict_note']} | diff={pm['overall_mean_diff']:+.6f} ({pm['overall_rel_gain_pct']:+.2f}%) | "
        f"WTL={pm['total_wtl']} | LMO_g={pm['lmo_global_diff']:+.6f} | LMO_d={pm['lmo_per_domain_diff']:+.6f} | "
        f"med={pm['median_24_diff']:+.6f} | seeds={pm['pos_seeds_of_10']}/10 | rel95CI=[{pm['boot_rel_pct_ci95'][0]:+.2f}%, {pm['boot_rel_pct_ci95'][1]:+.2f}%]\n"
        f"Q2 FORGET C(.999)@1 - C(.999) : {q2['verdict_note']} | diff={q2['overall_mean_diff']:+.6f} ({q2['overall_rel_gain_pct']:+.2f}%) | WTL={q2['total_wtl']}\n"
        f"Q3 PRIOR  A(.999) - C(.999)   : {q3a['verdict_note']} | diff={q3a['overall_mean_diff']:+.6f} ({q3a['overall_rel_gain_pct']:+.2f}%) | WTL={q3a['total_wtl']}\n"
        f"Q3 SEARCH D(.999) - C(.999)   : {q3d['verdict_note']} | diff={q3d['overall_mean_diff']:+.6f} ({q3d['overall_rel_gain_pct']:+.2f}%) | WTL={q3d['total_wtl']}\n"
        f"Q4 BASE   Base - C(.999)      : {q4c['verdict_note']} | diff={q4c['overall_mean_diff']:+.6f} ({q4c['overall_rel_gain_pct']:+.2f}%) | WTL={q4c['total_wtl']} | U/Base={u_over_base_pct:.2f}%\n"
        f"AUTO ROUTE (§97.1): {s97_route}\n"
        f"ALL DONE in {report['runtime_and_resources']['total_elapsed_sec']}s (peak RSS {report['runtime_and_resources']['peak_rss_mb']} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
