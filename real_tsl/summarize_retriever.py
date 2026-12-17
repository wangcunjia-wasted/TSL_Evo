"""Print complete per-source, multi-window, provenance, and latency tables from return_retriever_audit.json."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parent / "runs" / "phase0_v1_audit" / "return_retriever_audit.json").read_text(encoding="utf-8"))

for bkey in ("B15s", "B5s"):
    print(f"\n==================== {bkey} ====================")
    for dom in ("music_dev_5", "demand_10"):
        for cname in ("W10_M5_R85", "W6_M3_R85"):
            blk = d["results"][bkey][dom][cname]
            sm = blk["summary"]
            print(f"\n--- {bkey} {dom} {cname} Multi-Window ---")
            for wn in ("cross_seam", "first_5f_0_0.2s", "primary_0_2s", "mid_2_5s", "steady_5_20s", "full_A2", "full_life"):
                w = sm["windows"][wn]
                print(
                    f"  {wn:16s} base={w['base_seen']:.4f} all={w['all_seen']:.4f} lat={w['latest_seen']:.4f} mskA1={w['maskA1_seen']:.4f} m10={w['recent_mean10']:.4f} "
                    f"| Gs={w['G_all_seen_mean']:+.5f}({w['G_all_seen_wins']}) Gu={w['G_all_unseen_mean']:+.5f} DiD={w['DiD_all_mean']:+.5f}({w['DiD_all_wins']}) "
                    f"A1dr={w['A1_specific_contrib_mean']:+.5f} inv={w['invoke_rate_seen']*100:4.1f}%/{w['invoke_rate_unseen']*100:4.1f}%"
                )
            if bkey == "B15s" and cname == "W10_M5_R85":
                print(f"  Per-source ({bkey} {dom} {cname}, primary_0_2s):")
                for r in blk["per_source"]:
                    p = r["windows"]["primary_0_2s"]
                    iv = p["invoked_all_seen"]
                    ivu = p["invoked_all_unseen"]
                    print(
                        f"    {r['source_A']:16s} sn={r['n_snaps_seen_preA2']}(A1={r['n_snaps_seen_with_A1']}) "
                        f"base={p['base_seen']:.4f} all={p['all_seen']:.4f} lat={p['latest_seen']:.4f} mskA1={p['maskA1_seen']:.4f} m10={p['recent_mean10']:.4f} "
                        f"| Gs={p['G_all_seen']:+.5f} Gu={p['G_all_unseen']:+.5f} DiD={p['DiD_all']:+.5f} A1dr={p['A1_specific_contrib']:+.5f} "
                        f"| inv={iv['invoked_frames']:2d}f(1st={str(iv['first_invoke_rel_frames']):>4s}) +g={iv['sum_gain_on_invoked']:.3f} -l={iv['sum_loss_on_invoked']:.3f} prov={iv['invoked_provenance_frames']} | u_inv={ivu['invoked_frames']:2d}f"
                    )
