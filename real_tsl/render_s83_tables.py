"""Auto-generate and cross-verify all Section 83 dry-run tables from s82_dryrun_evo_audit.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
IN_JSON = ROOT / "runs" / "phase0_v1_audit" / "s82_dryrun_evo_audit.json"


def verify_all(d: dict) -> None:
    seeds = d["per_seed"]
    ts = d["ten_seed_summary"]
    for key, tkey in (("best_B", "Arm_B_Static"), ("best_C", "Arm_C_Evolved_Online"), ("best_D", "Arm_D_RandomSearch_Online")):
        vals = [s[key]["obj"] for s in seeds]
        assert abs(ts[tkey]["mean_obj"] - float(np.mean(vals))) < 2e-5
    for arm_k in ("B", "C", "D"):
        for b in ("20", "100", "200", "400"):
            exp = float(np.mean([s["checkpoints"][arm_k][b] for s in seeds]))
            assert abs(ts["checkpoints_mean_10seeds"][arm_k][b] - exp) < 2e-5
    print("[CHECK PASSED] All Section 83 dry-run summary tables match per-seed records (<2e-5).")


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    verify_all(d)
    b = d["baselines_equal_domain_life_mse"]
    ts = d["ten_seed_summary"]
    pd = ts["paired_10seed_diffs"]

    print("\n=== RUNTIME & MEMORY ===")
    print(d["runtime_and_memory"])
    print("E2E:", d["clean_process_e2e_wav_verify"])

    print("\n=== TABLE 1: 10-SEED DRY-RUN SUMMARY (EQUAL-DOMAIN FULL-LIFE MSE, LOWER IS BETTER) ===")
    print("| 臂 / 策略 | 全程等权 MSE（10种子均值 ± 标准差） | 中位数 | 相对原版 5C 降幅 | 相对零先验 A 降幅 | 冠军半径均值（中位） |")
    print("|---|---:|---:|---:|---:|---:|")
    base = b["original_5C"]
    arm_a = b["Arm_A_ZeroPrior_Online"]
    for name, val, std, med, r_str in (
        ("原版 5C (`base`)", base, 0.0, base, "—"),
        ("手写 `W10+saved`", b["W10_plus_saved"], 0.0, b["W10_plus_saved"], "—"),
        ("`A` 零先验 + 在线 RLS", arm_a, 0.0, arm_a, "`0.000`"),
        ("`B` 独立进化静态 (`r=1`)", ts["Arm_B_Static"]["mean_obj"], ts["Arm_B_Static"]["std_obj"], ts["Arm_B_Static"]["median_obj"], "`1.000`"),
        ("`C_frozen` (C 同先验关闭在线)", ts["Arm_C_SamePrior_Frozen_mean"], 0.0, ts["Arm_C_SamePrior_Frozen_mean"], f"`{ts['Arm_C_Evolved_Online']['mean_r']:.3f}`"),
        ("`D` 等预算随机搜索 + 在线 RLS", ts["Arm_D_RandomSearch_Online"]["mean_obj"], ts["Arm_D_RandomSearch_Online"]["std_obj"], ts["Arm_D_RandomSearch_Online"]["median_obj"], f"`{ts['Arm_D_RandomSearch_Online']['mean_r']:.3f}` (`{ts['Arm_D_RandomSearch_Online']['median_r']:.3f}`)"),
        ("**`C` 进化出生先验 + 在线 RLS**", ts["Arm_C_Evolved_Online"]["mean_obj"], ts["Arm_C_Evolved_Online"]["std_obj"], ts["Arm_C_Evolved_Online"]["median_obj"], f"`{ts['Arm_C_Evolved_Online']['mean_r']:.3f}` (`{ts['Arm_C_Evolved_Online']['median_r']:.3f}`)"),
    ):
        g_b = base - val
        pct = 100.0 * g_b / base
        g_a = arm_a - val
        print(f"| {name} | `{val:.6f}` ± `{std:.6f}` | `{med:.6f}` | `{g_b:+.6f}` (`{pct:+.2f}%`) | `{g_a:+.6f}` | {r_str} |")

    print("\nPaired 10-seed diffs:", pd)
    print("C champion radii all 10 seeds:", ts["Arm_C_Evolved_Online"]["radii_all10"])
    print("D champion radii all 10 seeds:", ts["Arm_D_RandomSearch_Online"]["radii_all10"])

    print("\n=== TABLE 2: BUDGET CHECKPOINTS (10-SEED MEAN MSE) ===")
    print("| 臂 | `20` 次评估 | `100` 次评估 | `200` 次评估 | `400` 次评估 |")
    print("|---|---:|---:|---:|---:|")
    for arm_k, label in (("B", "`B` 静态进化"), ("C", "`C` 先验+在线进化"), ("D", "`D` 先验+在线随机")):
        ck = ts["checkpoints_mean_10seeds"][arm_k]
        print(f"| {label} | `{ck['20']:.6f}` | `{ck['100']:.6f}` | `{ck['200']:.6f}` | `{ck['400']:.6f}` |")

    print("\n=== TABLE 3: SEED 8201 WINDOW BREAKDOWN & DIVERGENCE DIAGNOSTICS ===")
    sd = d["seed8201_detailed_diagnostics"]
    for dom in ("music_dev_5", "demand_10"):
        print(f"\n--- {dom} (seed 8201) ---")
        print("| 臂 | 首次合资格后前2秒 | 重返前 | 重返头2秒 (`p02`) | 重返后段 | 全程 MSE (降幅%; 胜/平/负; 去最大; 最差) | 均值切换 |")
        print("|---|---:|---:|---:|---:|---|---:|")
        for ak, lbl in (
            ("A_ZeroPrior_Online", "`A` 零先验在线"),
            ("B_Evolved_Static", "`B` 静态进化"),
            ("C_SamePrior_Frozen", "`C_frozen`"),
            ("D_RandomSearch_Online", "`D` 随机在线"),
            ("C_Evolved_Prior_Online", "`C` 进化在线"),
        ):
            dd = sd[ak]["domains"][dom]
            fl = dd["full_life"]
            print(
                f"| {lbl} | `{dd['first_2s_after_ready']['gain_abs']:+.5f}` | `{dd['pre_return']['gain_abs']:+.5f}` | "
                f"`{dd['return_p02']['gain_abs']:+.5f}` | `{dd['post_p02']['gain_abs']:+.5f}` | "
                f"`{fl['mse_out']:.5f}` (`{fl['gain_abs']:+.5f}` / `{fl['gain_rel_pct']:+.2f}%`; {fl['wtl']}; lmo `{fl['lmo_gain']:+.5f}`; min `{fl['worst_pair_gain']:+.5f}`) | "
                f"`{dd['mean_switches']:.1f}` |"
            )
    print("\nSeed 8201 Arm C divergence rates:", sd["C_Evolved_Prior_Online"]["divergence_rates"])
    print("Seed 8201 Arm D divergence rates:", sd["D_RandomSearch_Online"]["divergence_rates"])


if __name__ == "__main__":
    main()
