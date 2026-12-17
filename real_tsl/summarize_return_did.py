"""Print full multi-window and per-source tables from return_did_audit.json."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parent / "runs" / "phase0_v1_audit" / "return_did_audit.json").read_text(encoding="utf-8"))

for bkey in ("B15s", "B5s"):
    print(f"\n==================== {bkey} ====================")
    for dom in ("music_dev_5", "demand_10"):
        blk = d["results"][bkey][dom]
        sm = blk["summary"]
        print(f"\n--- {bkey} {dom} Multi-Window Summary ---")
        for wn in ("cross_seam", "first_5f_0_0.2s", "primary_0_2s", "mid_2_5s", "steady_5_20s", "full_A2"):
            w = sm["windows"][wn]
            print(
                f"  {wn:16s} off_s={w['mse_off_seen_mean']:.4f} on_s={w['mse_on_seen_mean']:.4f} "
                f"on_u={w['mse_on_unseen_mean']:.4f} m10={w['mse_recent_mean10_mean']:.4f} "
                f"| DiD={w['did_mean']:+.5f}(med={w['did_median']:+.5f},w={w['did_wins']}) "
                f"m2c={w['m2_carryover_mean']:+.5f} "
                f"| snap({w['n_with_preA2_snapshots']}): mse={str(w['diag_best_snap_mse_mean']):>7s} gain={str(w['diag_snap_gain_over_live_on_mean']):>8s}({w['diag_snap_wins_over_live_on']})"
            )
        print(f"  aux_band_0_2s_did_pp={sm['aux_band_0_2s_did_pp_mean']:+.3f}pp | mean_preSnaps={sm['mean_preA2_snapshots_seen']} | residual_delta_diff>0: {sm['n_residual_delta_diff_gt_0']}/{sm['n_sources']}")
        print(f"  Per-source ({bkey} {dom}, primary_0_2s):")
        for r in blk["per_source"]:
            p = r["windows"]["primary_0_2s"]
            m = r["mechanism"]
            ab = r["aux_band_0_2s"]
            print(
                f"    {r['source_A']:16s} (B={r['source_B']:14s}) off={p['mse_off_seen']:.4f} on_s={p['mse_on_seen']:.4f} on_u={p['mse_on_unseen']:.4f} m10={p['mse_recent_mean10']:.4f} "
                f"DiD={p['did_return_gain']:+.5f} | snap={str(p['diag_best_preA2_snapshot_mse']):>7s}(g={str(p['diag_snap_gain_over_live_on']):>8s}) "
                f"| preW={m['seen_writes_before_a2']:2d}{m['seen_fresh_merge_reg_before_a2']} sn={m['seen_snapshots_before_a2']} dL2={m['saved_delta_l2_diff_entering_a2']:.2f} "
                f"ro={m['seen_readout_at_a2_start']}/{m['unseen_readout_at_a2_start']} 1stW={str(m['seen_first_a2_write_rel_frames']):>3s}/{str(m['unseen_first_a2_write_rel_frames']):>3s} "
                f"| bDiD={ab['did_band_share_pp']:+.2f}pp"
            )
