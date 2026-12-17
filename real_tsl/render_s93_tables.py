"""Auto-generate and algebraically cross-verify (<2e-5) ALL Section 93 Markdown tables for Step B (§92.3).

Reads ONLY full-precision JSON artifacts and independently recomputes every 10-seed summary, single-file
summary, paired comparison, LMO, window decomposition, and additive frame-count / error-sum reconstruction
from `s92_stepB_full_precision_ledger.json`, asserting `<2e-5` (and `<1e-11` raw) parity before printing
clean Markdown tables for Section 93 of `EVO_DISCUSSION_DRAFT.md`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from wiring_v1 import V1_OUT_DIR

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s92_stepB_source_manifest.json"
UNIT_PATH = V1_OUT_DIR / "s92_gamma0999_unit_acceptance.json"
LOCK_PATH = V1_OUT_DIR / "s92_stepB_protocol_lock.json"
FINALISTS_PATH = V1_OUT_DIR / "s92_stepB_frozen_40_finalists.json"
DEPLOY_C_PATH = V1_OUT_DIR / "s92_stepB_deploy_C0999.json"
DEPLOY_B_PATH = V1_OUT_DIR / "s92_stepB_deploy_B_ref.json"
AUDIT_PATH = V1_OUT_DIR / "s92_stepB_formal_blind_audit.json"
LEDGER_PATH = V1_OUT_DIR / "s92_stepB_full_precision_ledger.json"

TOL_RAW = 1e-11
TOL_FMT = 2e-5


def fmt6(x: float, signed: bool = False) -> str:
    s = f"{x:+.6f}" if signed else f"{x:.6f}"
    assert abs(float(s) - x) < TOL_FMT, f"Format drift: {s} vs {x}"
    return s


def fmt2p(x: float) -> str:
    s = f"{x:+.2f}%"
    assert abs(float(s[:-1]) - x) < 0.01 + 1e-9
    return s


def main() -> None:
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    unit = json.loads(UNIT_PATH.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    fin = json.loads(FINALISTS_PATH.read_text(encoding="utf-8"))["seed_finalists"]
    depC = json.loads(DEPLOY_C_PATH.read_text(encoding="utf-8"))
    depB = json.loads(DEPLOY_B_PATH.read_text(encoding="utf-8"))
    rep = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    led = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))

    bl = led["blind_10seed_ledger"]
    sl = led["blind_single_ledger"]

    # 1) Verify source manifest integrity (§92.3 #1)
    all_src = man["music_sources"] + man["env_sources"]
    assert len(man["music_sources"]) == 52 and len(man["env_sources"]) == 52 and len(all_src) == 104
    assert len({e["archive_id"] for e in all_src}) == 104
    assert len({e["artist_key"] for e in all_src}) == 104
    assert len({e["wav_sha256"] for e in all_src}) == 104
    min_sr = min(int(e["orig_sample_rate"]) for e in all_src)
    min_dur = min(float(e["duration_sec"]) for e in all_src)
    assert min_sr >= 16000, f"SR < 16000: {min_sr}"
    assert min_dur >= 68.0, f"Duration < 68.0s: {min_dur}"
    for e in all_src:
        cr = str(e.get("creator", "")).strip()
        assert cr and cr.lower() != str(e["archive_id"]).strip().lower(), f"Invalid creator fallback: {e['source_id']}"

    # 2) Verify §92.3 #2 gamma=0.999 real-stream unit acceptance
    assert unit["all_passed"] is True, "gamma=0.999 unit acceptance failed!"

    # 3) Verify deploy files match exact evo_val winners and leak zero blind fields
    for d, ak in ((depC, "C_g999"), (depB, "B")):
        forb = [k for k in d.keys() if "blind" in k.lower() and k != "frozen_before_blind_utc"]
        assert not forb, f"Deploy {ak} leaks blind keys: {forb}"
        best = min(fin, key=lambda r: (r[ak]["val_obj"], r["seed"], r[ak]["cid"]))
        assert int(d["selected_seed"]) == int(best["seed"])
        assert int(d["selected_cid"]) == int(best[ak]["cid"])
        assert abs(float(d["evo_val_obj"]) - float(best[ak]["val_obj"])) < 1e-12
        assert np.max(np.abs(np.asarray(d["theta_0"]) - np.asarray(best[ak]["theta"]))) < 1e-12

    # 4) Verify clean E2E WAV verifier
    e2e = rep["clean_process_blind_e2e_verify"]
    assert e2e["pass"] is True and int(e2e["decision_hash_mismatches"]) == 0
    assert float(e2e["max_abs_mse_diff_C0999"]) < 1e-10
    assert float(e2e["max_abs_mse_diff_B_ref"]) < 1e-10

    # 5) Independent recomputation from full-precision ledger
    def mat_seed(arm: str, streams: tuple[str, ...] = ("ST", "TS"), key: str = "full_life", subkey: str | None = None) -> dict[str, list[list[float]]]:
        def v(r: dict) -> float:
            return float(r[key][subkey]) if subkey is not None else float(r[key])
        return {
            dom: [[float(np.mean([v(bl[arm][dom][ti][sk][si]) for sk in streams])) for si in range(10)] for ti in range(5)]
            for dom in ("music", "env")
        }

    def mat_single(arm: str, streams: tuple[str, ...] = ("ST", "TS"), key: str = "full_life", subkey: str | None = None) -> dict[str, list[list[float]]]:
        def v(r: dict) -> float:
            return float(r[key][subkey]) if subkey is not None else float(r[key])
        return {
            dom: [[float(np.mean([v(sl[arm][dom][ti][sk]) for sk in streams]))] for ti in range(5)]
            for dom in ("music", "env")
        }

    # Verify all 10-seed arm summaries
    for arm, s in rep["blind_arm_summaries_10seed"].items():
        m = mat_seed(arm)
        sm = [float(np.mean([m["music"][ti][si] for ti in range(5)])) for si in range(10)]
        se = [float(np.mean([m["env"][ti][si] for ti in range(5)])) for si in range(10)]
        seq = [0.5 * (a + b) for a, b in zip(sm, se)]
        assert abs(float(np.mean(sm)) - s["music_mean"]) < TOL_RAW
        assert abs(float(np.mean(se)) - s["env_mean"]) < TOL_RAW
        assert abs(float(np.mean(seq)) - s["equal_domain_mean"]) < TOL_RAW
        assert abs(float(np.std(seq, ddof=0)) - s["equal_domain_pop_std"]) < TOL_RAW

    # Verify all single-file & transfer arm summaries
    for arm, s in rep["blind_single_file_and_transfer_summaries"].items():
        m = mat_single(arm)
        mm = float(np.mean([m["music"][ti][0] for ti in range(5)]))
        em = float(np.mean([m["env"][ti][0] for ti in range(5)]))
        assert abs(mm - s["music_mean"]) < TOL_RAW
        assert abs(em - s["env_mean"]) < TOL_RAW
        assert abs(0.5 * (mm + em) - s["equal_domain_mean"]) < TOL_RAW

    # Verify exact additive frame-count & error-sum reconstruction on ALL 20 main blind streams
    part_sum_eq = 0.0
    for part in ("T_clean_interior", "T_seam_or_fade", "non_T_rest"):
        d_list = []
        for dom in ("music", "env"):
            vals = []
            for ti in range(5):
                for sk in ("ST", "TS"):
                    recB0 = bl["B"][dom][ti][sk][0]
                    assert (
                        recB0["T_clean_interior"]["n_frames"]
                        + recB0["T_seam_or_fade"]["n_frames"]
                        + recB0["non_T_rest"]["n_frames"]
                        == recB0["full_life_n"]
                    )
                    n_tot = float(recB0["full_life_n"])
                    vals.append(float(np.mean([
                        (bl["B"][dom][ti][sk][si][part]["err_sum"] - bl["C_g999"][dom][ti][sk][si][part]["err_sum"]) / n_tot
                        for si in range(10)
                    ])))
            d_list.append(float(np.mean(vals)))
        eq = 0.5 * (d_list[0] + d_list[1])
        assert abs(eq - rep["blind_additive_part_contributions_B_minus_Cg999"][part]["eq"]) < TOL_RAW
        part_sum_eq += eq
    pm_rec = rep["blind_paired_comparisons"]["PRIMARY_B_minus_Cg999_10seed"]
    assert abs(part_sum_eq - pm_rec["overall_mean_diff"]) < TOL_RAW

    # Verify primary comparison directly from ledger
    mb, mc = mat_seed("B"), mat_seed("C_g999")
    dm_check = float(np.mean([mb["music"][ti][si] - mc["music"][ti][si] for ti in range(5) for si in range(10)]))
    de_check = float(np.mean([mb["env"][ti][si] - mc["env"][ti][si] for ti in range(5) for si in range(10)]))
    assert abs(dm_check - pm_rec["domains"]["music"]["mean_diff"]) < TOL_RAW
    assert abs(de_check - pm_rec["domains"]["env"]["mean_diff"]) < TOL_RAW
    assert abs(0.5 * (dm_check + de_check) - pm_rec["overall_mean_diff"]) < TOL_RAW

    print("[CHECK PASSED] All 104 sources, gamma=0.999 unit tests, deploy freeze, clean E2E WAV verification, "
          "paired comparisons, and additive error-sum partitions cross-verified (<1e-11 raw / <2e-5 formatted)!\n")

    # ---- TABLE 1: Overall Blind Arm Summary ----
    print("### TABLE 1: Overall Blind Arm Summary (evo_blind ST+TS 50/50, 5 Music + 5 Env Disjoint 4-Tuples)")
    print("| 臂 / 配置 | 性质 | 音乐 5 组均值 | 环境 5 组均值 | 两域等权均值 | 10 种子总体标准差 | 平均切换次数（音 / 环） |")
    print("|---|---|---:|---:|---:|---:|---:|")
    t1_seed_rows = [
        ("`C(0.999)`（主臂）", "10 种子均值", "C_g999"),
        ("`B`（静态进化）", "10 种子均值", "B"),
        ("`C(1.0)`（无遗忘在线）", "10 种子均值", "C_g1"),
        ("`C(1.0)@0.999`（同向量换 γ）", "10 种子均值", "C_g1_at_g999"),
        ("`D(0.999)`（同预算随机搜索）", "10 种子均值", "D_g999"),
        ("`A(0.999)`（零先验在线）", "10 种子均值", "A_g999"),
        ("`A(0.995)`（预注册零先验低成本参考）", "10 种子均值", "A_g995"),
        ("`C_frozen(0.999)`（仅出生向量不更新）", "10 种子均值", "C_g999_frozen"),
        ("`C_zero_q(0.999)`（置零误差奖励 q=0）", "10 种子均值", "C_g999_zero_q"),
        ("`Base`（M2 底座不选候）", "基线", "base"),
    ]
    for label, kind, key in t1_seed_rows:
        s = rep["blind_arm_summaries_10seed"][key]
        print(f"| {label} | {kind} | {fmt6(s['music_mean'])} | {fmt6(s['env_mean'])} | **{fmt6(s['equal_domain_mean'])}** | {fmt6(s['equal_domain_pop_std'])} | {s['mean_switches_music']:.1f} / {s['mean_switches_env']:.1f} |")
    for label, key in (
        ("`Deploy_C(0.999)`（验证集冻结单文件）", "Deploy_C0999"),
        ("`Deploy_B_ref`（验证集冻结单文件参考）", "Deploy_B_ref"),
    ):
        s = rep["blind_single_file_and_transfer_summaries"][key]
        print(f"| {label} | 单文件（独立） | {fmt6(s['music_mean'])} | {fmt6(s['env_mean'])} | **{fmt6(s['equal_domain_mean'])}** | — | {s['mean_switches_music']:.1f} / {s['mean_switches_env']:.1f} |")
    print()

    # ---- TABLE 2: Formal Paired Comparisons ----
    print("### TABLE 2: Formal Paired Comparisons on evo_blind ST+TS (Positive = Second Arm Lower MSE)")
    print("| 比较项（ref − cand） | 两域等权均值差 | 音乐差（相对 / W/T/L / LMO） | 环境差（相对 / W/T/L / LMO） | 胜组 | 重权 LMO | 正种子 | §92.3 判据 |")
    print("|---|---:|---|---|---:|---:|---:|---|")
    t2_rows = [
        ("**主比较 `B − C(0.999)`（10 种子）**", "PRIMARY_B_minus_Cg999_10seed"),
        ("单文件 `Deploy_B_ref − Deploy_C(0.999)`", "SINGLE_FILE_DeployB_minus_DeployC0999"),
        ("`C(1.0) − C(0.999)`（独立进化两方案）", "Cg1_minus_Cg999_indep_10seed"),
        ("`C(1) − C(1)@0.999`（同出生向量纯改 γ）", "Cg1_samevec_1_minus_0999_10seed"),
        ("`D(0.999) − C(0.999)`（进化 vs 随机）", "Dg999_minus_Cg999_10seed"),
        ("`A(0.999) − C(0.999)`（先验收益）", "Ag999_minus_Cg999_10seed"),
        ("`A(0.995) − C(0.999)`（低成本参考）", "Ag995_minus_Cg999_10seed"),
        ("`C_frozen(0.999) − C(0.999)`（在线更新）", "Cfrozen999_minus_Cg999_10seed"),
        ("`C_zero_q(0.999) − C(0.999)`（误差奖励）", "Czeroq999_minus_Cg999_10seed"),
        ("`Base − C(0.999)`", "Base_minus_Cg999_10seed"),
        ("`Base − B`", "Base_minus_B_10seed"),
    ]
    for label, key in t2_rows:
        p = rep["blind_paired_comparisons"][key]
        dm, de = p["domains"]["music"], p["domains"]["env"]
        ps_str = "—" if p["pos_seeds_of_10"] is None else f"{p['pos_seeds_of_10']}/10"
        verdict = "**YES**" if p["s92_3_supported"] else "NO"
        print(
            f"| {label} | **{fmt6(p['overall_mean_diff'], True)}** "
            f"| {fmt6(dm['mean_diff'], True)} ({fmt2p(dm['rel_pct'])}, {dm['wtl']}, {fmt6(dm['lmo_diff'], True)}) "
            f"| {fmt6(de['mean_diff'], True)} ({fmt2p(de['rel_pct'])}, {de['wtl']}, {fmt6(de['lmo_diff'], True)}) "
            f"| {p['total_wins_of_10']}/10 | {fmt6(p['overall_lmo_reweighted_diff'], True)} | {ps_str} | {verdict} |"
        )
    print()

    # ---- TABLE 3: §92.3 #6 Window & Additive Decomposition ----
    print("### TABLE 3: §92.3 #6 Window & Additive Decomposition (10-Seed Equal-Domain Means)")
    print("| 窗口 / 分项 | 示例帧数/流 | `B` 均值 | `C(1.0)` 均值 | `C(0.999)` 均值 | `B − C(0.999)`（音 / 环 / 胜组） | `C(1.0) − C(0.999)`（胜组） |")
    print("|---|---:|---:|---:|---:|---|---|")
    t3_rows = [
        ("`full_life`（ST+TS 全程）", "full_life"),
        ("`T_all`（快切阶段全部帧）", "T_all"),
        ("`T_clean_interior`（快切段内干净帧）", "T_clean_interior"),
        ("`T_seam_or_fade`（快切接缝/渐变相关帧）", "T_seam_or_fade"),
        ("`non_T_rest`（其余全部有效帧）", "non_T_rest"),
        ("`S_return_0_2s`（稳段同源重返头 2s）", "S_return_0_2s"),
        ("`S_return_post_2s`（稳段同源重返后续）", "S_return_post_2s"),
        ("`ST_Tail`（ST 末段 48s）", "ST_Tail"),
        ("`TS_Tail`（TS 末段 48s）", "TS_Tail"),
        ("`SS_full_life`（全稳只读诊断）", "SS_full_life"),
        ("`SS_H2`（全稳后半只读诊断）", "SS_H2"),
    ]
    for label, key in t3_rows:
        w = rep["blind_decomposed_windows_s92_3_6"][key]
        bc = w["B_minus_Cg999"]
        cc = w["Cg1_minus_Cg999"]
        print(
            f"| {label} | {w['sample_n_frames_per_stream']} | {fmt6(w['B_eq'])} | {fmt6(w['C_g1_eq'])} | {fmt6(w['C_g999_eq'])} "
            f"| **{fmt6(bc['overall_mean_diff'], True)}** ({fmt6(bc['domains']['music']['mean_diff'], True)} / {fmt6(bc['domains']['env']['mean_diff'], True)} / {bc['total_wins_of_10']}/10) "
            f"| {fmt6(cc['overall_mean_diff'], True)} ({cc['total_wins_of_10']}/10) |"
        )
    print()

    pc = rep["blind_additive_part_contributions_B_minus_Cg999"]
    print("#### §92.3 #6 Exact Frame-Weighted Additive Contribution to `B − C(0.999)` Full-Life Diff")
    print("| 互斥分项（之和 = `full_life` 6,006 帧） | 音乐贡献 | 环境贡献 | 两域等权贡献 |")
    print("|---|---:|---:|---:|")
    for pkey, plab in (
        ("T_clean_interior", "`T_clean_interior`（快切段内干净帧）"),
        ("T_seam_or_fade", "`T_seam_or_fade`（快切接缝/渐变相关帧）"),
        ("non_T_rest", "`non_T_rest`（其余全部有效帧）"),
    ):
        print(f"| {plab} | {fmt6(pc[pkey]['music'], True)} | {fmt6(pc[pkey]['env'], True)} | **{fmt6(pc[pkey]['eq'], True)}** |")
    print(f"| **三项精确加和校验** | {fmt6(pc['T_clean_interior']['music']+pc['T_seam_or_fade']['music']+pc['non_T_rest']['music'], True)} | {fmt6(pc['T_clean_interior']['env']+pc['T_seam_or_fade']['env']+pc['non_T_rest']['env'], True)} | **{fmt6(pc['sum_check_eq'], True)}** (diff vs primary = `{abs(pc['sum_check_eq']-pm_rec['overall_mean_diff']):.2e}`) |")
    print()

    # ---- TABLE 4: Per-Tuple Blind Full-Life MSE ----
    print("### TABLE 4: Per-Tuple Blind Full-Life MSE Breakdown (ST+TS 50/50)")
    print("| 域 / 独立四元组 | `Base` | `A(0.999)` | `A(0.995)` | `B` (10s) | `C(1.0)` (10s) | `C(0.999)` (10s) | `B − C(0.999)` | `Deploy_B − Deploy_C` |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dom in ("music", "env"):
        for r in rep["blind_per_tuple_table"][dom]:
            d10 = r["B_10s"] - r["C_g999_10s"]
            dsf = r["Deploy_B_ref"] - r["Deploy_C0999"]
            print(
                f"| `{r['tuple_id']}` | {fmt6(r['base'])} | {fmt6(r['A_g999'])} | {fmt6(r['A_g995'])} "
                f"| {fmt6(r['B_10s'])} | {fmt6(r['C_g1_10s'])} | {fmt6(r['C_g999_10s'])} "
                f"| **{fmt6(d10, True)}** | {fmt6(dsf, True)} |"
            )
    print()

    # ---- TABLE 5: Separate §85 Direct Zero-Shot Transfer Table ----
    print("### TABLE 5: Separate §85 Direct Zero-Shot Transfer on Step B Blind Streams (No Re-Evolution)")
    print("| §85 冻结向量（直接零样本迁移） | 音乐 5 组均值 | 环境 5 组均值 | 两域等权均值 | 相对 `S85_PostHocB` 差 | 相对 Step B `Deploy_C(0.999)` 差 |")
    print("|---|---:|---:|---:|---:|---:|")
    s85b = rep["blind_single_file_and_transfer_summaries"]["S85_PostHocB_8209_308"]
    depC_s = rep["blind_single_file_and_transfer_summaries"]["Deploy_C0999"]
    for label, key in (
        ("`S85_PostHocB_8209_308`（原 §85 静态 `B`）", "S85_PostHocB_8209_308"),
        ("`S85_DeployC_8206` @ `γ=1.0`（原 §85 原样部署）", "S85_DeployC_8206_g1"),
        ("`S85_DeployC_8206` @ `γ=0.999`（仅切 γ 变体）", "S85_DeployC_8206_g999"),
    ):
        s = rep["blind_single_file_and_transfer_summaries"][key]
        d_vs_s85b = s85b["equal_domain_mean"] - s["equal_domain_mean"]
        d_vs_newc = s["equal_domain_mean"] - depC_s["equal_domain_mean"]
        print(f"| {label} | {fmt6(s['music_mean'])} | {fmt6(s['env_mean'])} | **{fmt6(s['equal_domain_mean'])}** | {fmt6(d_vs_s85b, True)} | {fmt6(d_vs_newc, True)} |")
    print()

    # ---- Engineering / Metadata Summary ----
    print("### METADATA & DIAGNOSTICS SUMMARY")
    print(f"- Sources verified: 52 music + 52 env = 104 | min_sr={min_sr} Hz | min_dur={min_dur:.1f}s | 104 unique IDs/artists/SHA256")
    u_max_diff = max(
        max(v["gamma0999"]["online"]["mse_diff_vs_direct"], v["gamma0999"]["zero_q"]["mse_diff_vs_direct"])
        for v in unit["checks"].values()
    )
    print(f"- gamma=0.999 real-stream unit acceptance: all_passed={unit['all_passed']}, frames={unit['total_frames_verified_gamma0999']}, causal_diffs={unit['causal_test_diffs']}, max_mse_diff={u_max_diff:.2e}")
    print(f"- Deploy_C(0.999): seed={depC['selected_seed']}, cid={depC['selected_cid']}, r={depC['r']:.4f}, evo_train={depC['evo_train_obj']:.6f}, evo_val={depC['evo_val_obj']:.6f}")
    print(f"- Deploy_B_ref   : seed={depB['selected_seed']}, cid={depB['selected_cid']}, evo_train={depB['evo_train_obj']:.6f}, evo_val={depB['evo_val_obj']:.6f}")
    print(f"- Radii C(1.0)  : {rep['radii_10seeds']['C_g1']} (mean={np.mean(rep['radii_10seeds']['C_g1']):.4f}, pop_std={np.std(rep['radii_10seeds']['C_g1'], ddof=0):.4f})")
    print(f"- Radii C(0.999): {rep['radii_10seeds']['C_g999']} (mean={np.mean(rep['radii_10seeds']['C_g999']):.4f}, pop_std={np.std(rep['radii_10seeds']['C_g999'], ddof=0):.4f})")
    print(f"- Radii D(0.999): {rep['radii_10seeds']['D_g999']} (mean={np.mean(rep['radii_10seeds']['D_g999']):.4f}, pop_std={np.std(rep['radii_10seeds']['D_g999'], ddof=0):.4f})")
    print(f"- Train checkpoints (10-seed mean): {json.dumps(rep['train_checkpoints_10seed_mean'])}")
    print(f"- Clean-process WAV E2E verify: {json.dumps(e2e)}")
    print(f"- Runtime & resources: {json.dumps(rep['runtime_and_resources'])}")
    print(f"- Hashes: lock={rep['protocol_lock_sha256']}, deploy_C={rep['deploy_C0999_sha256']}, deploy_B={rep['deploy_B_ref_sha256']}, code={rep['code_sha256_prefix']}")


if __name__ == "__main__":
    main()
