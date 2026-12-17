"""Extract full cost curves, per-source disagreement gains, and per-seed contrasts from path2_incremental_audit.json."""
import json
from pathlib import Path
import numpy as np

p = Path(__file__).resolve().parent / "runs" / "phase0_v1_audit" / "path2_incremental_audit.json"
d = json.loads(p.read_text(encoding="utf-8"))

for scale in ("raw_linear", "train_equalized"):
    print(f"\n==================== {scale} ====================")
    for dom_name, blk, s_key, r_key in (
        ("Music 60s", d["results"][scale]["music_dev_60s"], "summary_60s", "per_source_60s"),
        ("DEMAND 60s", d["results"][scale]["demand_10_loo"], "summary_60s", "per_source_60s"),
        ("DEMAND 300s", d["results"][scale]["demand_10_loo"], "summary_300s", "per_source_300s"),
    ):
        sm = blk[s_key]
        print(f"\n--- {dom_name} Cost Curve (% of oracle) & Switch Rate ---")
        for m in ("mean10", "mean10_hyst", "mean10_plus_off", "mean10_plus_on", "sel_obs_ctrl", "sel_off", "sel_on", "sel_onHead_offPred", "sel_offHead_onPred", "5c_on"):
            v = sm[m]
            cc = " ".join([f"{k}:{v['cost_curve'][k]*100:5.2f}" for k in ("c0.00", "c0.02", "c0.05", "c0.10", "c0.20", "c0.40")])
            print(f"  {m:18s} sh={v['share_active']*100:5.2f}% top1={v['top1_active']*100:5.2f}% sw={v['switch_rate']*100:5.2f}% | {cc}")
        print("  Contrasts (pp):", sm["contrasts_share_pp"])

        if dom_name in ("Music 60s", "DEMAND 60s", "DEMAND 300s"):
            print(f"  Per-source ({dom_name}) sel_on vs m10 & sel_obs & sameHead + disagreement:")
            for r in blk[r_key]:
                m10 = r["mean10"]["share_active"] * 100
                obs = r["sel_obs_ctrl"]["share_active"] * 100
                soff = r["sel_off"]["share_active"] * 100
                son = r["sel_on"]["share_active"] * 100
                sh_off = r["sel_onHead_offPred"]["share_active"] * 100
                da = r["disagree_sel_on_vs_m10"]
                print(
                    f"    {r['source']:20s} m10={m10:5.2f} obs={obs:5.2f} sOff={soff:5.2f} sOn={son:5.2f} "
                    f"d(on-m10)={son-m10:+5.2f} d(on-obs)={son-obs:+5.2f} d(sameH)={son-sh_off:+5.2f} "
                    f"| dis={da['disagree_rate']*100:4.1f}% gain={da['net_gain_share_on_dis']*100:+5.2f}pp "
                    f"(shift={da['posthoc_shifted_gain']*100:+5.2f}, stay={da['posthoc_stayed_gain']*100:+5.2f})"
                )
