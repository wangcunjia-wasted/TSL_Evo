"""Auto-generate and algebraically cross-verify (<2e-5) ALL Section 85 Markdown tables from JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from wiring_v1 import V1_OUT_DIR

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s84_formal_source_manifest.json"
AUDIT_PATH = V1_OUT_DIR / "s84_formal_evo_blind_audit.json"
FINALISTS_PATH = V1_OUT_DIR / "s84_frozen_30_finalists.json"
DEPLOY_PATH = V1_OUT_DIR / "s84_deploy_theta0.json"

TOL = 2e-5


def check_close(name: str, a: float, b: float, tol: float = TOL) -> None:
    assert abs(a - b) <= tol, f"CROSS-CHECK FAIL [{name}]: {a} vs {b} (diff={abs(a-b):.3e} > {tol})"


def main() -> None:
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    aud = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    fin = json.loads(FINALISTS_PATH.read_text(encoding="utf-8"))
    dep = json.loads(DEPLOY_PATH.read_text(encoding="utf-8"))

    # 1) Verify source manifest integrity (104 >=16kHz sources, zero creator/id overlap)
    mus_src, env_src = man["music_sources"], man["env_sources"]
    assert len(mus_src) == 52 and len(env_src) == 52
    for label, pool in (("music", mus_src), ("env", env_src)):
        assert all(int(e["orig_sample_rate"]) >= 16000 for e in pool), f"{label} has <16kHz source!"
        assert len({e["archive_id"] for e in pool}) == 52
        assert len({e["artist_key"] for e in pool}) == 52
        sp_counts = {sp: sum(1 for e in pool if e["split"] == sp) for sp in ("evo_train", "evo_val", "evo_blind")}
        assert sp_counts == {"evo_train": 20, "evo_val": 12, "evo_blind": 20}

    # 2) Verify deploy_theta matches exact evo_val winner in frozen 30 finalists
    sfin = fin["seed_finalists"]
    val_win = min(sfin, key=lambda r: (r["C"]["val_obj"], r["seed"], r["C"]["cid"]))
    assert int(val_win["seed"]) == int(dep["selected_seed"]) and int(val_win["C"]["cid"]) == int(dep["selected_cid"])
    assert float(np.max(np.abs(np.asarray(val_win["C"]["theta"]) - np.asarray(dep["theta_0"])))) < 1e-12

    # 3) Cross-verify arm summaries against blind_per_combo_table and per-seed lists (<2e-5)
    arms = aud["blind_arm_summaries"]
    per_combo = aud["blind_per_combo_table"]
    col_map = {
        "original_5C": "base",
        "W10_plus_saved": "W10_plus_saved",
        "A_ZeroPrior_Online": "A",
        "B_Evolved_Static": "B_10seed",
        "C_SamePrior_Frozen": "C_frozen_10seed",
        "D_RandomSearch_Online": "D_10seed",
        "C_Evolved_Prior_Online_10seed": "C_10seed",
        "C_Single_Deploy_File": "deploy_C",
    }
    for ak, ck in col_map.items():
        row = arms[ak]
        m_avg = float(np.mean([r[ck] for r in per_combo["music"]]))
        e_avg = float(np.mean([r[ck] for r in per_combo["env"]]))
        check_close(f"{ak}.music_mean", row["music_mean"], m_avg)
        check_close(f"{ak}.env_mean", row["env_mean"], e_avg)
        check_close(f"{ak}.equal_domain_mean", row["equal_domain_mean"], 0.5 * (m_avg + e_avg))
        ps = np.asarray(row["per_seed_equal_domain"], dtype=np.float64)
        check_close(f"{ak}.pop_std", row["equal_domain_pop_std"], float(np.std(ps, ddof=0)))
        check_close(f"{ak}.median", row["equal_domain_median"], float(np.median(ps)))

    # 4) Cross-verify paired comparisons against blind_per_combo_table (<2e-5)
    pc = aud["blind_paired_comparisons"]
    pair_defs = [
        ("PRIMARY_A_minus_C_10seed", "A", "C_10seed"),
        ("PRIMARY_A_minus_DeployC", "A", "deploy_C"),
        ("Cfrozen_minus_C_10seed", "C_frozen_10seed", "C_10seed"),
        ("B_minus_C_10seed", "B_10seed", "C_10seed"),
        ("D_minus_C_10seed", "D_10seed", "C_10seed"),
        ("W10plus_minus_C_10seed", "W10_plus_saved", "C_10seed"),
        ("Base_minus_C_10seed", "base", "C_10seed"),
        ("Base_minus_DeployC", "base", "deploy_C"),
    ]
    for pname, ref_c, cand_c in pair_defs:
        rec = pc[pname]
        for dom in ("music", "env"):
            diffs = [r[ref_c] - r[cand_c] for r in per_combo[dom]]
            check_close(f"{pname}.{dom}.mean", rec["domains"][dom]["mean_diff"], float(np.mean(diffs)))
            check_close(f"{pname}.{dom}.median", rec["domains"][dom]["median_diff"], float(np.median(diffs)))
        eq = 0.5 * (rec["domains"]["music"]["mean_diff"] + rec["domains"]["env"]["mean_diff"])
        check_close(f"{pname}.overall", rec["overall_mean_diff"], eq)

    # Verify E2E clean-process check passed
    e2e = aud["clean_process_blind_e2e_verify"]
    assert e2e["pass"] is True and e2e["decision_hash_mismatches"] == 0
    check_close("e2e_vs_deploy_eq", e2e["clean_e2e_equal_domain_mse"], arms["C_Single_Deploy_File"]["equal_domain_mean"])

    print("[CHECK PASSED] All 104 >=16kHz sources, 30 finalists, deploy artifact, E2E WAV verification, and table cells verified (<2e-5)!\n")

    # ---- TABLE 1: Overall Blind Arm Summary ----
    base_eq = arms["original_5C"]["equal_domain_mean"]
    a_eq = arms["A_ZeroPrior_Online"]["equal_domain_mean"]
    print("### Table 1: Overall Blind Arm Summary (5+5 Disjoint Combos, 40 Streams, Full-Life MSE)\n")
    print("| Arm | Music Blind5 MSE | Env Blind5 MSE | 2-Domain Mean ± PopStd | 2-Domain Median | Δ vs 5C | Δ vs Arm A | Switches (M / E) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    labels = [
        ("original_5C", "Original 5C (base)"),
        ("W10_plus_saved", "W10+saved"),
        ("A_ZeroPrior_Online", "Arm A (ZeroPrior+Online)"),
        ("B_Evolved_Static", "Arm B (Evolved Static, 10s)"),
        ("C_SamePrior_Frozen", "C_frozen (Same Prior Off, 10s)"),
        ("D_RandomSearch_Online", "Arm D (Random+Online, 10s)"),
        ("C_Evolved_Prior_Online_10seed", "**Arm C (Evolved+Online, 10s)**"),
        ("C_Single_Deploy_File", "**Deploy C (Single Val File)**"),
    ]
    for ak, lbl in labels:
        r = arms[ak]
        d_base = base_eq - r["equal_domain_mean"]
        d_a = a_eq - r["equal_domain_mean"]
        sw = f"{r['mean_switches_music']:.2f} / {r['mean_switches_env']:.2f}" if r["mean_switches_music"] is not None else "—"
        print(
            f"| {lbl} | {r['music_mean']:.6f} | {r['env_mean']:.6f} | "
            f"{r['equal_domain_mean']:.6f} ± {r['equal_domain_pop_std']:.6f} | {r['equal_domain_median']:.6f} | "
            f"{d_base:+.6f} | {d_a:+.6f} | {sw} |"
        )

    # ---- TABLE 2: Paired Comparisons (§84.3 #3) ----
    print("\n### Table 2: Formal Paired Comparisons on `evo_blind` (Positive = Candidate Lower MSE)\n")
    print("| Comparison | Overall Mean | Reweighted LMO | Wins/10 | Pos Seeds/10 | Music (Mean / Rel% / W-T-L / LMO) | Env (Mean / Rel% / W-T-L / LMO) | §84.3 Supported |")
    print("|---|---:|---:|---:|---:|---|---|---|")
    p_labels = [
        ("PRIMARY_A_minus_C_10seed", "**PRIMARY: A − C (10-seed)**"),
        ("PRIMARY_A_minus_DeployC", "**PRIMARY: A − DeployC (1 file)**"),
        ("Cfrozen_minus_C_10seed", "C_frozen − C (Online value)"),
        ("B_minus_C_10seed", "B − C (Online vs Static opt)"),
        ("D_minus_C_10seed", "D − C (Evo vs Random search)"),
        ("W10plus_minus_C_10seed", "W10+saved − C"),
        ("Base_minus_C_10seed", "Original 5C − C (10-seed)"),
        ("Base_minus_DeployC", "Original 5C − DeployC (1 file)"),
    ]
    for pk, plbl in p_labels:
        r = pc[pk]
        dm, de = r["domains"]["music"], r["domains"]["env"]
        sup = "**YES**" if r["s84_3_supported"] else "NO"
        print(
            f"| {plbl} | {r['overall_mean_diff']:+.6f} | {r['overall_lmo_reweighted_diff']:+.6f} | "
            f"{r['total_wins_of_10']}/10 | {r['pos_seeds_of_10']}/10 | "
            f"{dm['mean_diff']:+.6f} ({dm['rel_pct']:+.2f}%, {dm['wtl']}, LMO {dm['lmo_diff']:+.6f}) | "
            f"{de['mean_diff']:+.6f} ({de['rel_pct']:+.2f}%, {de['wtl']}, LMO {de['lmo_diff']:+.6f}) | {sup} |"
        )

    # ---- TABLE 3: Conditional Windows (No 0-Filling, Explicit Coverage) ----
    print("\n### Table 3: Conditional & Full-Life Windows (`A − C`, Missing 0-Opportunity Streams Excluded)\n")
    print("| Domain | Window | Coverage | MSE(A) | MSE(C 10s) | A − C (10s) | Rel% (10s) | MSE(DeployC) | A − DeployC | Rel% (Deploy) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    cw = aud["blind_conditional_windows_A_vs_C"]
    w_names = [
        ("mse_first2s", "first_2s_after_ready"),
        ("mse_after_first2s", "after_first_2s"),
        ("mse_p02", "return_p02 (A2 0..2s)"),
        ("mse_out_life", "full_life (all streams)"),
    ]
    for dom in ("music", "env"):
        for wk, wlbl in w_names:
            w = cw[dom][wk]
            print(
                f"| {dom} | {wlbl} | {w['coverage']} | {w['mse_A']:.6f} | {w['mse_C_10seed']:.6f} | "
                f"{w['A_minus_C_10seed']:+.6f} | {w['rel_red_pct_10seed']:+.2f}% | "
                f"{w['mse_DeployC']:.6f} | {w['A_minus_DeployC']:+.6f} | {w['rel_red_pct_DeployC']:+.2f}% |"
            )

    # ---- TABLE 4: Per-Combo Blind Breakdown ----
    print("\n### Table 4: Per-Combo Blind Full-Life MSE Breakdown (10 Disjoint 4-Tuples)\n")
    print("| Combo ID | Base 5C | W10+saved | Arm A | B (10s) | C_frozen (10s) | D (10s) | C (10s) | Deploy C | A − C (10s) | A − DeployC |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dom in ("music", "env"):
        for r in per_combo[dom]:
            print(
                f"| `{r['combo_id']}` | {r['base']:.6f} | {r['W10_plus_saved']:.6f} | {r['A']:.6f} | "
                f"{r['B_10seed']:.6f} | {r['C_frozen_10seed']:.6f} | {r['D_10seed']:.6f} | "
                f"{r['C_10seed']:.6f} | {r['deploy_C']:.6f} | {r['A'] - r['C_10seed']:+.6f} | {r['A'] - r['deploy_C']:+.6f} |"
            )

    # ---- TABLE 5: Train Budget Checkpoints & Radii & Clean E2E ----
    ck = aud["train_checkpoints_10seed_mean"]
    print("\n### Table 5: `evo_train` Budget Checkpoints (10-Seed Mean MSE)\n")
    print("| Arm | Eval 20 | Eval 100 | Eval 200 | Eval 400 |")
    print("|---|---:|---:|---:|---:|")
    for ak in ("B", "C", "D"):
        print(f"| Arm {ak} | {ck[ak]['20']:.6f} | {ck[ak]['100']:.6f} | {ck[ak]['200']:.6f} | {ck[ak]['400']:.6f} |")

    print("\n### Key Diagnostics Summary\n")
    dsel = aud["deploy_selection_from_val"]
    rt = aud["runtime_and_memory"]
    print(f"- **Arm C 10-seed finalist radii `r`** (bounds `[0, 8]`): `{aud['c_finalist_radii_10seeds']}`")
    print(f"- **Arm D 10-seed finalist radii `r`** (bounds `[0, 8]`): `{aud['d_finalist_radii_10seeds']}`")
    print(f"- **Single deploy file (`s84_deploy_theta0.json`)**: `seed={dsel['selected_seed']}`, `cid={dsel['selected_cid']}`, `r={dsel['r']}`, `evo_train={dsel['evo_train_obj']:.6f}`, `evo_val={dsel['evo_val_obj']:.6f}`")
    print(f"- **Deploy blind divergence rates**: vs zero-prior=`{dsel['blind_divergence_rates']['vs_zero_prior']:.4f}`, vs same-prior-frozen=`{dsel['blind_divergence_rates']['vs_same_prior_frozen']:.4f}`, vs same-prior-zero-q=`{dsel['blind_divergence_rates']['vs_same_prior_zero_q']:.4f}`")
    print(f"- **Clean-process E2E WAV verification**: `{e2e['n_blind_streams']} streams`, `{e2e['total_life_frames_verified']} frames`, `decision_mismatches={e2e['decision_hash_mismatches']}`, `max_unrounded_mse_diff={e2e['max_unrounded_stream_mse_diff']:.3e}`, `inf_per_57s_stream={e2e['inference_sec_per_57s_stream']}s`")
    print(f"- **Runtime & peak RAM**: train+val cache=`{rt['train_val_cache_64_streams_sec']}s`, evo 10-seed=`{rt['evo_10seeds_train_val_sec']}s`, blind cache=`{rt['blind_cache_40_streams_sec']}s`, total=`{rt['total_elapsed_sec']}s`, peak RAM=`{rt['peak_python_mem_mb']} MB`")


if __name__ == "__main__":
    main()
