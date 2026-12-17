"""Auto-generate and cross-verify all Section 72 Markdown tables directly from JSON artifacts (§71.2)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
V1 = ROOT / "runs" / "phase0_v1_audit"
MANIFEST_PATH = ROOT / "data" / "replication_source_manifest.json"
AUDIT_PATH = V1 / "return_replication_audit.json"
ROUTE_A_PATH = V1 / "route_a_archive_accounting.json"


def verify_summary_consistency(audit: dict) -> None:
    """Assert every summary cell matches the exact mean of per_combo values and algebraic identities."""
    for dom, bmap in audit["results"].items():
        for bkey, cmap in bmap.items():
            for cname, blk in cmap.items():
                combos = blk["per_combo"]
                sm = blk["summary"]["windows"]
                for wn, w in sm.items():
                    for field, cfield in (
                        ("mse_base_seen", "mse_base_seen"),
                        ("mse_all_seen", "mse_all_seen"),
                        ("mse_all_unseen", "mse_all_unseen"),
                        ("mse_lat_seen", "mse_lat_seen"),
                        ("mse_mask_seen", "mse_mask_seen"),
                        ("mse_m10_seen", "mse_m10_seen"),
                        ("G_seen_mean", "G_seen"),
                        ("G_unseen_mean", "G_unseen"),
                        ("DiD_mean", "DiD"),
                        ("mask_drop_mean", "mask_drop"),
                        ("all_vs_lat_mean", "all_vs_lat"),
                    ):
                        exp = float(np.mean([c["windows"][wn][cfield] for c in combos]))
                        assert abs(w[field] - exp) < 2e-5, f"Mismatch {dom}/{bkey}/{cname}/{wn}/{field}: {w[field]} vs {exp}"
                    assert abs((w["mse_base_seen"] - w["mse_all_seen"]) - w["G_seen_mean"]) < 2e-5
                    assert abs((w["G_seen_mean"] - w["G_unseen_mean"]) - w["DiD_mean"]) < 2e-5
                    assert abs((w["mse_mask_seen"] - w["mse_all_seen"]) - w["mask_drop_mean"]) < 2e-5
                    assert abs((w["mse_lat_seen"] - w["mse_all_seen"]) - w["all_vs_lat_mean"]) < 2e-5
    print("[CHECK PASSED] All summary tables match raw per-combo records and algebraic identities (<2e-5).")


def main() -> None:
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    ra = json.loads(ROUTE_A_PATH.read_text(encoding="utf-8"))
    verify_summary_consistency(audit)

    print("\n=== TABLE 0: NEW SOURCES ===")
    print("Music (12 new distinct artists):")
    for m in man["music_new_sources"]:
        print(f"  {m['source_id']} | {m['bucket']} | {m['creator']} | {m['orig_filename']} | {m['duration_sec']:.1f}s | sha={m['wav_sha256'][:12]}")
    print("DEMAND (8 new scenes):")
    for d in man["demand_new_sources"]:
        print(f"  {d['source_id']} | {d['scene_code']} | {d['duration_sec']:.1f}s | sha={d['wav_sha256'][:12]}")

    print("\n=== TABLE 1: PRIMARY & AUXILIARY MULTI-WINDOW TABLES ===")
    for dom in ("music_rep", "demand_rep"):
        print(f"\n--- {dom} (B15s W10 primary + B15s W6 + B5s W10/W6) ---")
        print("| 档位 / 时间窗 | 原版真流 | 全池真流 | 全池假流 | 最近一张真流 | 屏蔽匹配真流 | 十帧均值 | `G_seen`（胜/平/负） | 去最大后 `G_seen` | `G_unseen` | `DiD`（胜/平/负） | `mask_drop` | `all-lat` | 出手率（真/假） |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bkey, cname, wins in (
            ("B15s", "W10_M5_R85", ["primary_0_2s", "cross_seam", "first_5f_0_0.2s", "mid_2_5s", "steady_5_20s", "full_target", "full_life"]),
            ("B15s", "W6_M3_R85", ["primary_0_2s", "steady_5_20s", "full_life"]),
            ("B5s", "W10_M5_R85", ["primary_0_2s", "full_life"]),
            ("B5s", "W6_M3_R85", ["primary_0_2s", "full_life"]),
        ):
            sm = audit["results"][dom][bkey][cname]["summary"]
            for wn in wins:
                w = sm["windows"][wn]
                tag = f"`{bkey}·{cname.split('_')[0]}` · `{wn}`"
                print(
                    f"| {tag} | `{w['mse_base_seen']:.5f}` | `{w['mse_all_seen']:.5f}` | `{w['mse_all_unseen']:.5f}` | "
                    f"`{w['mse_lat_seen']:.5f}` | `{w['mse_mask_seen']:.5f}` | `{w['mse_m10_seen']:.5f}` | "
                    f"`{w['G_seen_mean']:+.5f}` ({w['G_seen_wtl']}) | `{w['G_seen_leave_max_out']:+.5f}` | "
                    f"`{w['G_unseen_mean']:+.5f}` | `{w['DiD_mean']:+.5f}` ({w['DiD_wtl']}) | "
                    f"`{w['mask_drop_mean']:+.5f}` | `{w['all_vs_lat_mean']:+.5f}` | "
                    f"`{w['invoke_rate_seen']*100:.1f}% / {w['invoke_rate_unseen']*100:.1f}%` |"
                )

        # Print Layer 1 / Layer 2 & Compute Summary for B15s W10 & W6
        for cname in ("W10_M5_R85", "W6_M3_R85"):
            sm = audit["results"][dom]["B15s"][cname]["summary"]
            p02 = sm["windows"]["primary_0_2s"]
            st = sm["windows"]["steady_5_20s"]
            print(
                f"  [{dom} B15s {cname}] L1_pass={sm['layer1_pass']} | L2={sm['layer2_status']} (opp={sm['layer2_opportunity_count']}: {sm['layer2_opportunities']}) "
                f"| worst_G_seen_p02={p02['G_seen_worst']:+.5f} worst_G_unseen_p02={p02['G_unseen_worst']:+.5f} "
                f"| worst_G_seen_steady={st['G_seen_worst']:+.5f} worst_G_unseen_steady={st['G_unseen_worst']:+.5f} "
                f"| compute={sm['compute_cost']}"
            )

    print("\n=== TABLE 2: PER-COMBO & PER-HALF BREAKDOWN (B15s W10 primary_0_2s) ===")
    for dom in ("music_rep", "demand_rep"):
        print(f"\n--- {dom} per combo (B15s W10_M5_R85 primary_0_2s) ---")
        print("| 组合 (`A / C`) | `base` | `all` | `lat` | `mask` | `m10` | `G_seen` | `G_unseen` | `DiD` | `mask_drop` | `steady G_s/G_u` | 有效 `A/C` 匹配池 & 实召明细 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for c in audit["results"][dom]["B15s"]["W10_M5_R85"]["per_combo"]:
            w = c["windows"]["primary_0_2s"]
            st = c["windows"]["steady_5_20s"]
            aa = c["halves"]["AA"]
            cc = c["halves"]["CC"]
            aa_det = [(d["primary_source"], d["frames"], f"@{d['archived_at']}") for d in aa["windows"]["primary_0_2s"]["invoked_snap_details"]]
            cc_det = [(d["primary_source"], d["frames"], f"@{d['archived_at']}") for d in cc["windows"]["primary_0_2s"]["invoked_snap_details"]]
            detail = (
                f"AA:{aa['n_snaps_pre_target']}(m={aa['n_snaps_pre_target_matched']}){aa_det}; "
                f"CC:{cc['n_snaps_pre_target']}(m={cc['n_snaps_pre_target_matched']}){cc_det}"
            )
            print(
                f"| `{c['combo_id']}` (`{c['A']}` / `{c['C']}`) | `{w['mse_base_seen']:.5f}` | `{w['mse_all_seen']:.5f}` | "
                f"`{w['mse_lat_seen']:.5f}` | `{w['mse_mask_seen']:.5f}` | `{w['mse_m10_seen']:.5f}` | "
                f"`{w['G_seen']:+.5f}` | `{w['G_unseen']:+.5f}` | `{w['DiD']:+.5f}` | `{w['mask_drop']:+.5f}` | "
                f"`{st['G_seen']:+.5f} / {st['G_unseen']:+.5f}` | {detail} |"
            )

    print("\n=== TABLE 3: ROUTE A 5-BUCKET ARCHIVE ACCOUNTING (B15s W10) ===")
    for grp_label, blk_map in (("OLD DEV", ra["old_dev_separate"]), ("NEW REPLICATION", ra["new_replication_separate"])):
        print(f"\n--- {grp_label} ---")
        for name, blk in blk_map.items():
            print(f"  {name} (N={blk['n_streams']}): buckets={blk['bucket_counts']} | unarchived_useful_state={blk['unarchived_useful_state_count']}")
            for r in blk["per_stream"]:
                print(
                    f"    {r['source_id']:18s} {r['bucket']:24s} w_x1={r['n_writes_with_x1']:2d} live_x1={r['live_x1_frac_at_target']:.2f} "
                    f"arch_x1={r['n_arch_x1_pre_target']} inv_x1={r['inv_x1_frames_p02']:2d}f G={r['G_seen_p02']:+.5f} "
                    f"endX1_offG={str(r['end_x1_offline_gain_p02']):>9s} archX1_offG={str(r['best_arch_x1_offline_gain_p02']):>9s} unarch_useful={r['unarchived_useful_state']}"
                )


if __name__ == "__main__":
    main()
