"""Auto-generate and cross-verify all Section 74 Markdown tables directly from saved_pool_and_selector_audit.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
IN_JSON = ROOT / "runs" / "phase0_v1_audit" / "saved_pool_and_selector_audit.json"

BUCKET2_SOURCES = ("cc0_15", "demand_nfield", "demand_nriver", "demand_pstation", "demand_spsquare")


def verify_part1(d: dict) -> None:
    for bkey in ("B15s", "B5s"):
        for dom in ("music_dev_5", "demand_10"):
            blk = d["part1_saved_pool"][bkey][dom]
            pairs = blk["per_pair"]
            for sm_key, p_s_key, p_u_key in (
                ("summary_W10_snaps", "windows_snaps_seen", "windows_snaps_unseen"),
                ("summary_W10_plus_saved", "windows_plus_seen", "windows_plus_unseen"),
            ):
                sm = blk[sm_key]
                for wn, w in sm.items():
                    exp_gs = float(np.mean([p[p_s_key][wn]["gain"] for p in pairs]))
                    exp_gu = float(np.mean([p[p_u_key][wn]["gain"] for p in pairs]))
                    exp_mb = float(np.mean([p[p_s_key][wn]["mse_base"] for p in pairs]))
                    exp_mo = float(np.mean([p[p_s_key][wn]["mse_out"] for p in pairs]))
                    assert abs(w["G_seen"] - exp_gs) < 2e-5
                    assert abs(w["G_unseen"] - exp_gu) < 2e-5
                    assert abs((w["G_seen"] - w["G_unseen"]) - w["DiD"]) < 2e-5
                    assert abs((exp_mb - exp_mo) - w["G_seen"]) < 2e-5
    print("[CHECK PASSED] All Part 1 tables match per-pair records & algebraic identities (<2e-5).")


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    verify_part1(d)

    print("\n=== PART 1A: SUMMARY COMPARISON (W10_snaps vs W10_plus_saved) ===")
    print("| 域 / 档位 / 窗口 | 策略 | 原版真流 | 输出真流 | `G_seen`（胜/平/负） | `G_unseen`（最差） | `DiD` | 真流正收益 / 亏损 | 假流亏损 | 出手率（真/假） |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bkey in ("B15s", "B5s"):
        wins = ("primary_0_2s", "steady_5_20s", "full_life") if bkey == "B15s" else ("primary_0_2s", "full_life")
        for dom in ("music_dev_5", "demand_10"):
            blk = d["part1_saved_pool"][bkey][dom]
            for wn in wins:
                for label, sm_key in (("W10_snaps", "summary_W10_snaps"), ("W10+saved", "summary_W10_plus_saved")):
                    w = blk[sm_key][wn]
                    print(
                        f"| `{dom}·{bkey}` · `{wn}` | `{label}` | `{w['mse_base_seen']:.5f}` | `{w['mse_out_seen']:.5f}` | "
                        f"`{w['G_seen']:+.5f}` ({w['G_seen_wtl']}) | `{w['G_unseen']:+.5f}` (`{w['G_unseen_worst']:+.5f}`) | "
                        f"`{w['DiD']:+.5f}` | `+{w['tot_pos_gain_seen']:.3f} / -{w['tot_neg_loss_seen']:.3f}` | "
                        f"`-{w['tot_neg_loss_unseen']:.3f}` | `{w['invoke_rate_seen']*100:.1f}% / {w['invoke_rate_unseen']*100:.1f}%` |"
                    )

    print("\n=== PART 1B: COMPUTE & SWITCH OVERHEAD (B15s) ===")
    for dom in ("music_dev_5", "demand_10"):
        blk = d["part1_saved_pool"]["B15s"][dom]
        sw_sn = float(np.mean([p["switches"]["snaps_seen"] for p in blk["per_pair"]]))
        sw_pl = float(np.mean([p["switches"]["plus_seen"] for p in blk["per_pair"]]))
        sw_snu = float(np.mean([p["switches"]["snaps_unseen"] for p in blk["per_pair"]]))
        sw_plu = float(np.mean([p["switches"]["plus_unseen"] for p in blk["per_pair"]]))
        print(f"  {dom}: compute={blk['compute_summary']} | mean_switches_seen={sw_sn:.1f}->{sw_pl:.1f} | unseen={sw_snu:.1f}->{sw_plu:.1f}")

    print("\n=== PART 1C: 5 BUCKET-2 STREAMS (B15s primary_0_2s) ===")
    print("| 来源 | `W10_snaps G_s` | `W10+saved G_s` | `W10+saved G_u` | `saved`可用帧 | 满5次结算帧 | `saved`调用帧(`首帧`) | 错过正收益 | `saved`实得/实亏 | 主窗内`saved`版本 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    all_b15_pairs = d["part1_saved_pool"]["B15s"]["music_dev_5"]["per_pair"] + d["part1_saved_pool"]["B15s"]["demand_10"]["per_pair"]
    for p in all_b15_pairs:
        if p["source_A"] in BUCKET2_SOURCES:
            g_sn = p["windows_snaps_seen"]["primary_0_2s"]["gain"]
            g_pl = p["windows_plus_seen"]["primary_0_2s"]["gain"]
            gu_pl = p["windows_plus_unseen"]["primary_0_2s"]["gain"]
            dg = p["saved_diag_p02_seen"]
            print(
                f"| `{p['source_A']}` | `{g_sn:+.5f}` | `{g_pl:+.5f}` | `{gu_pl:+.5f}` | "
                f"`{dg['saved_avail_frames']}` | `{dg['saved_ready5_frames']}` | "
                f"`{dg['saved_invoked_frames']}` (`{dg['first_inv_saved_rel']}`) | "
                f"`+{dg['missed_pos_gain_saved']:.4f}` | `+{dg['actual_gain_saved']:.4f} / -{dg['actual_loss_saved']:.4f}` | "
                f"`{p['saved_versions_seen_in_p02']}` |"
            )

    print("\n=== PART 1D: ALL 15 PAIRS SAVED-AVAIL / READY5 / INVOKED SUMMARY (B15s primary_0_2s) ===")
    for dom in ("music_dev_5", "demand_10"):
        pairs = d["part1_saved_pool"]["B15s"][dom]["per_pair"]
        print(
            f"  {dom} seen: sum_avail={sum(p['saved_diag_p02_seen']['saved_avail_frames'] for p in pairs)} "
            f"sum_ready5={sum(p['saved_diag_p02_seen']['saved_ready5_frames'] for p in pairs)} "
            f"sum_inv_saved={sum(p['saved_diag_p02_seen']['saved_invoked_frames'] for p in pairs)} "
            f"sum_missed_pos={sum(p['saved_diag_p02_seen']['missed_pos_gain_saved'] for p in pairs):.4f} "
            f"sum_loss_saved={sum(p['saved_diag_p02_seen']['actual_loss_saved'] for p in pairs):.4f}"
        )
        print(
            f"  {dom} unseen: sum_avail={sum(p['saved_diag_p02_unseen']['saved_avail_frames'] for p in pairs)} "
            f"sum_ready5={sum(p['saved_diag_p02_unseen']['saved_ready5_frames'] for p in pairs)} "
            f"sum_inv_saved={sum(p['saved_diag_p02_unseen']['saved_invoked_frames'] for p in pairs)} "
            f"sum_loss_saved={sum(p['saved_diag_p02_unseen']['actual_loss_saved'] for p in pairs):.4f}"
        )

    print("\n=== PART 2: TINY CAUSAL SELECTOR BENCHMARKS (B15s, min_evid=5) ===")
    for bname, blk in d["part2_causal_selector"].items():
        print(f"\n--- {blk['label']} (avg_train={blk['avg_train_samples']}, top_weights={blk['top_lin2x_weights']}) ---")
        print("| 策略 | 主窗 `G_seen`（胜/平/负） | 主窗 `G_unseen` | 主窗 `DiD` | 主窗真/假总误用亏损 | 稳态 `G_seen / G_unseen` | 全程 `G_seen / G_unseen` | 全程总误用亏损 | 出手率（主窗真/假） |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pname, pw in blk["summary"].items():
            p02 = pw["primary_0_2s"]
            st = pw["steady_5_20s"]
            lf = pw["full_life"]
            print(
                f"| `{pname}` | `{p02['G_seen']:+.5f}` ({p02['G_seen_wtl']}) | `{p02['G_unseen']:+.5f}` | "
                f"`{p02['DiD']:+.5f}` | `-{p02['tot_misuse_loss_both']:.3f}` | "
                f"`{st['G_seen']:+.5f} / {st['G_unseen']:+.5f}` | "
                f"`{lf['G_seen']:+.5f} / {lf['G_unseen']:+.5f}` | `-{lf['tot_misuse_loss_both']:.2f}` | "
                f"`{p02['invoke_rate_seen']*100:.1f}% / {p02['invoke_rate_unseen']*100:.1f}%` |"
            )


if __name__ == "__main__":
    main()
