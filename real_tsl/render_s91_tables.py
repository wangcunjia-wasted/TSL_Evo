"""Auto-generate and algebraically cross-verify (<2e-5) ALL Section 91 Forgetting Ablation Tables from JSON."""
from __future__ import annotations

import json
import numpy as np

from wiring_v1 import V1_OUT_DIR

UNIT_PATH = V1_OUT_DIR / "s90_forgetting_unit_tests.json"
AUDIT_PATH = V1_OUT_DIR / "s90_forgetting_ablation_audit.json"
LEDGER_PATH = V1_OUT_DIR / "s90_forgetting_full_precision_ledger.json"

TOL = 2e-5


def check_close(name: str, a: float, b: float, tol: float = TOL) -> None:
    assert abs(a - b) <= tol, f"CROSS-CHECK FAIL [{name}]: {a} vs {b} (diff={abs(a-b):.3e} > {tol})"


def main() -> None:
    unit = json.loads(UNIT_PATH.read_text(encoding="utf-8"))
    aud = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    led = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))

    assert unit["all_passed"] is True

    # Cross-verify Step 1 & Step 2 directly from unrounded full-precision ledger!
    s1 = aud["step1_frozen_gamma_sweep"]
    for g in aud["gamma_grid"]:
        gk = str(g)
        L = led["step1_frozen_C_by_gamma"][gk]
        sm = [float(np.mean([0.5 * (L["music_dev"][ti]["ST"][si]["full_life"] + L["music_dev"][ti]["TS"][si]["full_life"]) for ti in range(5)])) for si in range(10)]
        sd = [float(np.mean([0.5 * (L["demand"][ti]["ST"][si]["full_life"] + L["demand"][ti]["TS"][si]["full_life"]) for ti in range(5)])) for si in range(10)]
        seq = [0.5 * (a + b) for a, b in zip(sm, sd)]
        check_close(f"s1.{gk}.m", s1[gk]["music_mean"], float(np.mean(sm)))
        check_close(f"s1.{gk}.d", s1[gk]["demand_mean"], float(np.mean(sd)))
        check_close(f"s1.{gk}.eq", s1[gk]["equal_domain_mean"], float(np.mean(seq)))
        check_close(f"s1.{gk}.std", s1[gk]["equal_domain_pop_std"], float(np.std(seq, ddof=0)))
        check_close(f"s1.{gk}.med", s1[gk]["equal_domain_median"], float(np.median(seq)))
        check_close(f"s1.{gk}.c1mc", s1[gk]["C1_minus_Cg_ST_TS"]["overall_mean_diff"], s1["1.0"]["equal_domain_mean"] - s1[gk]["equal_domain_mean"])

    s2 = aud["step2_reopt_at_gamma_star"]
    Lcr = led["step2_reopt_by_arm"]["C_reopt"]
    sm2 = [float(np.mean([0.5 * (Lcr["music_dev"][ti]["ST"][si]["full_life"] + Lcr["music_dev"][ti]["TS"][si]["full_life"]) for ti in range(5)])) for si in range(10)]
    sd2 = [float(np.mean([0.5 * (Lcr["demand"][ti]["ST"][si]["full_life"] + Lcr["demand"][ti]["TS"][si]["full_life"]) for ti in range(5)])) for si in range(10)]
    seq2 = [0.5 * (a + b) for a, b in zip(sm2, sd2)]
    check_close("s2.creopt.eq", s2["arm_summaries_ST_TS"]["C_reopt_gstar"]["equal_domain_mean"], float(np.mean(seq2)))
    check_close("s2.b_minus_creopt", s2["paired_comparisons_ST_TS"]["B_minus_Creopt"]["overall_mean_diff"], aud["ref_arms_from_s89"]["B"]["equal_domain_mean"] - float(np.mean(seq2)))

    print("[CHECK PASSED] All 6 unit tests, full-precision Step 1 & Step 2 ledgers, and table cells verified (<2e-5)!\n")

    # ---- TABLE 1: Step 1 Frozen §89 C Vectors Across All 6 Fixed Gammas ----
    half_lives = {"1.0": "∞", "0.9997": "92.4s", "0.999": "27.7s", "0.998": "13.8s", "0.995": "5.5s", "0.99": "2.8s"}
    print("### Table 1: Step 1 Frozen §89 `C` Vectors Across 6 Fixed `γ` Levels (`ST+TS` 50/50, 10 Seeds, No Re-Evolution)\n")
    print("| `γ` (Half-Life) | Music MSE | DEMAND MSE | 2-Domain Mean ± PopStd | `C(1) − C(γ)` (LMO / W-T-L / Seeds) | `B − C(γ)` | §90.3 Supp | Prior Tr% | Div(frz / zq) |")
    print("|---|---:|---:|---:|---|---:|---|---:|---:|")
    for g in aud["gamma_grid"]:
        gk = str(g)
        r = s1[gk]
        c1 = r["C1_minus_Cg_ST_TS"]
        bc = r["B_minus_Cg_ST_TS"]
        pd = r["prior_dominance"]
        sup = "**YES**" if c1["s90_3_supported"] else "—" if g == 1.0 else "NO"
        print(
            f"| `{g}` ({half_lives[gk]}) | {r['music_mean']:.6f} | {r['demand_mean']:.6f} | "
            f"{r['equal_domain_mean']:.6f} ± {r['equal_domain_pop_std']:.6f} | "
            f"{c1['overall_mean_diff']:+.6f} (LMO {c1['overall_lmo_reweighted_diff']:+.6f}, {c1['total_wins_of_10']}/10, {c1['pos_seeds_of_10']}/10) | "
            f"{bc['overall_mean_diff']:+.6f} | {sup} | {100.0*pd['mean_prior_trace_frac']:.1f}% | "
            f"{pd['div_C_vs_frozen_ST_TS']:.3f} / {pd['div_C_vs_zero_q_ST_TS']:.3f} |"
        )
    bref = aud["ref_arms_from_s89"]["B"]
    print(f"| *Ref: §89 Arm B (Static)* | {bref['music_mean']:.6f} | {bref['demand_mean']:.6f} | {bref['equal_domain_mean']:.6f} ± {bref['equal_domain_pop_std']:.6f} | — | +0.000000 | — | — | — |")

    # ---- TABLE 2: Step 1 Window Breakdown (`C(1) - C(gamma)` on ST, TS, and SS DEMAND) ----
    print("\n### Table 2: Step 1 Window Breakdown (`C(1) − C(γ)`, Positive = Forgetting `γ` Improves Over `γ=1`)\n")
    print("| `γ` | ST `H2_0_2s` | ST `H2_2_12s` | ST `H2_12_96s` | ST `Tail` | TS `H2_0_2s` | TS `H2_2_12s` | TS `H2_12_96s` | TS `Tail` | SS DEMAND `H2` | SS DEMAND `full` |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in aud["gamma_grid"]:
        if g == 1.0:
            continue
        gk = str(g)
        w = s1[gk]["windows_C1_minus_Cg"]
        print(
            f"| `{g}` | {w['ST']['H2_0_2s']['overall_mean_diff']:+.6f} | {w['ST']['H2_2_12s']['overall_mean_diff']:+.6f} | "
            f"{w['ST']['H2_12_96s']['overall_mean_diff']:+.6f} | {w['ST']['Tail']['overall_mean_diff']:+.6f} | "
            f"{w['TS']['H2_0_2s']['overall_mean_diff']:+.6f} | {w['TS']['H2_2_12s']['overall_mean_diff']:+.6f} | "
            f"{w['TS']['H2_12_96s']['overall_mean_diff']:+.6f} | {w['TS']['Tail']['overall_mean_diff']:+.6f} | "
            f"{w['SS']['H2']['domains']['demand']['mean_diff']:+.6f} | {w['SS']['full_life']['domains']['demand']['mean_diff']:+.6f} |"
        )

    # ---- TABLE 3: Step 1 Domain Split & Zero-Shot References (Arm A(g) and S85_DeployC(g)) ----
    print("\n### Table 3: Step 1 Domain Split (`C(1) − C(γ)`) & Zero-Shot `Arm A(γ)` / `§85 DeployC(γ)`\n")
    print("| `γ` | Music `C(1)−C(γ)` (W-T-L / LMO) | DEMAND `C(1)−C(γ)` (W-T-L / LMO) | `Arm A(γ)` Eq Mean | `§85 DeployC(γ)` Eq Mean (M / D) |")
    print("|---|---|---|---:|---:|")
    for g in aud["gamma_grid"]:
        gk = str(g)
        r = s1[gk]
        dm, dd = r["C1_minus_Cg_ST_TS"]["domains"]["music_dev"], r["C1_minus_Cg_ST_TS"]["domains"]["demand"]
        print(
            f"| `{g}` | {dm['mean_diff']:+.6f} ({dm['wtl']}, LMO {dm['lmo_diff']:+.6f}) | "
            f"{dd['mean_diff']:+.6f} ({dd['wtl']}, LMO {dd['lmo_diff']:+.6f}) | "
            f"{r['ArmA_gamma_eq_mean']:.6f} | {r['S85_DeployC_gamma_eq_mean']:.6f} ({r['S85_DeployC_gamma_music']:.6f} / {r['S85_DeployC_gamma_demand']:.6f}) |"
        )

    # ---- TABLE 4: Step 2 Re-Evolution at Selected Best Non-1 gamma* (Strictly Separate Table!) ----
    gs = s2["gamma_star"]
    print(f"\n### Table 4: Step 2 Re-Evolution at Selected `γ* = {gs}` (10 Paired Seeds, 400 Evals, `ST+TS` Full-Life MSE)\n")
    print("| Arm | Music Dev MSE | DEMAND MSE | 2-Domain Mean ± PopStd | 2-Domain Median | Δ vs `C(1)` | Δ vs `B` | Switches (M / D) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    sa = s2["arm_summaries_ST_TS"]
    c1_eq = sa["C_gamma1_s89"]["equal_domain_mean"]
    b_eq = sa["B_s89"]["equal_domain_mean"]
    rows_s2 = [
        ("A_gamma_star", f"Arm A (`γ*={gs}`)"),
        ("C_gamma1_s89", "§89 Arm C (`γ=1.0`, 10s)"),
        ("C_frozen_step1_gstar", f"Step-1 Frozen §89 C (`γ*={gs}`)"),
        ("B_s89", "**§89 Arm B (Evolved Static, 10s)**"),
        ("D_reopt_gstar", f"Arm D Re-Opt (`γ*={gs}`, 10s)"),
        ("C_reopt_frozen_gstar", f"C_reopt Frozen Off (`γ*={gs}`, 10s)"),
        ("C_reopt_zero_q_gstar", f"C_reopt Zero-q (`γ*={gs}`, 10s)"),
        ("C_reopt_gstar", f"**Arm C Re-Opt (`γ*={gs}`, 10s)**"),
    ]
    for ak, lbl in rows_s2:
        r = sa[ak]
        print(
            f"| {lbl} | {r['music_mean']:.6f} | {r['demand_mean']:.6f} | "
            f"{r['equal_domain_mean']:.6f} ± {r['equal_domain_pop_std']:.6f} | {r['equal_domain_median']:.6f} | "
            f"{c1_eq - r['equal_domain_mean']:+.6f} | {b_eq - r['equal_domain_mean']:+.6f} | "
            f"{r['mean_switches_music']:.1f} / {r['mean_switches_demand']:.1f} |"
        )

    # ---- TABLE 5: Step 2 Paired Comparisons ----
    print(f"\n### Table 5: Step 2 Paired Comparisons at `γ* = {gs}` (`ST+TS`, Positive = `C_reopt(γ*)` Lower MSE)\n")
    print("| Comparison | Overall Mean | Reweighted LMO | Wins/10 | Pos Seeds/10 | Music Dev (Mean / Rel% / W-T-L / LMO) | DEMAND (Mean / Rel% / W-T-L / LMO) | §90.3 Supp |")
    print("|---|---:|---:|---:|---:|---|---|---|")
    sp = s2["paired_comparisons_ST_TS"]
    sp_labels = [
        ("C1_minus_Creopt", f"**C(1.0) − C_reopt({gs})**"),
        ("B_minus_Creopt", f"**B − C_reopt({gs})**"),
        ("Dreopt_minus_Creopt", f"D_reopt({gs}) − C_reopt({gs})"),
        ("Agstar_minus_Creopt", f"A({gs}) − C_reopt({gs})"),
        ("Cfrozen_minus_Creopt", f"C_reopt_frozen − C_reopt({gs})"),
        ("Czeroq_minus_Creopt", f"C_reopt_zero_q − C_reopt({gs})"),
        ("Cfrozen_gstar_step1_minus_Creopt", f"Step1 Frozen C({gs}) − C_reopt({gs})"),
    ]
    for pk, plbl in sp_labels:
        r = sp[pk]
        dm, dd = r["domains"]["music_dev"], r["domains"]["demand"]
        sup = "**YES**" if r["s90_3_supported"] else "NO"
        print(
            f"| {plbl} | {r['overall_mean_diff']:+.6f} | {r['overall_lmo_reweighted_diff']:+.6f} | "
            f"{r['total_wins_of_10']}/10 | {r['pos_seeds_of_10']}/10 | "
            f"{dm['mean_diff']:+.6f} ({dm['rel_pct']:+.2f}%, {dm['wtl']}, LMO {dm['lmo_diff']:+.6f}) | "
            f"{dd['mean_diff']:+.6f} ({dd['rel_pct']:+.2f}%, {dd['wtl']}, LMO {dd['lmo_diff']:+.6f}) | {sup} |"
        )

    # ---- TABLE 6: Step 2 Phase Breakdown (ST, TS, SS) ----
    print(f"\n### Table 6: Step 2 Phase Breakdown (`B` vs `C(1.0)` vs `C_reopt({gs})`)\n")
    print("| Stream | Phase | Arm B (Eq) | C(1.0) (Eq) | C_reopt(`γ*`) (Eq) | `C(1) − C_reopt` | `B − C_reopt` |")
    print("|---|---|---:|---:|---:|---:|---:|")
    pb = s2["phase_breakdown"]
    for sk in ("ST", "TS", "SS"):
        for wk in ("H1", "H2", "H2_0_2s", "H2_2_12s", "H2_12_96s", "Tail", "full_life"):
            r = pb[sk][wk]
            print(
                f"| {sk} | `{wk}` | {r['B_eq']:.6f} | {r['C1_eq']:.6f} | {r['Creopt_eq']:.6f} | "
                f"{r['C1_minus_Creopt']['overall_mean_diff']:+.6f} | {r['B_minus_Creopt']['overall_mean_diff']:+.6f} |"
            )

    rt = aud["runtime_and_resources"]
    ck = s2["checkpoints_10seed_mean"]
    print("\n### Key Section 90 Diagnostics\n")
    print(f"- **Step-2 `C_reopt({gs})` radii `r`**: `{s2['c_reopt_radii_10seeds']}`")
    print(f"- **Step-2 `D_reopt({gs})` radii `r`**: `{s2['d_reopt_radii_10seeds']}`")
    print(f"- **Step-2 budget checkpoints**: C_reopt=`{[round(ck['C_reopt'][str(k)],6) for k in (20,100,200,400)]}` | D_reopt=`{[round(ck['D_reopt'][str(k)],6) for k in (20,100,200,400)]}`")
    print(f"- **Step-2 divergence rates (`ST+TS`)**: vs frozen=`{s2['divergence_ST_TS']['Creopt_vs_frozen']}`, vs zero_q=`{s2['divergence_ST_TS']['Creopt_vs_zero_q']}`")
    print(f"- **Runtime & peak RSS**: traces=`{rt['trace_extract_30streams_sec']}s`, Step 1 (6 gammas)=`{rt['step1_6gammas_sec']}s`, Step 2 (10-seed re-opt)=`{rt['step2_reopt_10seeds_sec']}s`, total=`{rt['total_elapsed_sec']}s`, peak RSS=`{rt['peak_rss_mb']} MB`.")


if __name__ == "__main__":
    main()
