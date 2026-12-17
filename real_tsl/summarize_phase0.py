"""Print concise tables from Phase 0 audit JSONs for Section 58 reporting."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "runs" / "phase0_audit"
d = json.loads((BASE / "five_baselines_audit.json").read_text(encoding="utf-8"))

for wk, wv in d["by_warmup"].items():
    print(f"\n================ {wk} (warmup={wv['warmup_sec']}s) ================")
    for sp in ("dev_ge60", "dev_lt60", "field_demand"):
        blk = wv["splits"][sp]
        print(f"--- {sp} ---")
        for r in blk["per_recording"]:
            ar = r["always_rest"]
            ao = r["always_on"]
            ld = r["current_loudness"]
            sh = r["short_0.4s"]
            lg = r["long_raw"]
            oc = r["oracle_dp"]
            ab = r["ablation"]
            print(
                f"  {r['id']:16s} {r['duration_sec']:5.1f}s sup={r['mean_supply']:.3f} | "
                f"rest={ar['net']:+6.1f}(a={ar['alive']}) "
                f"on={ao['net']:+6.1f}(a={ao['alive']}) "
                f"loud={ld['net']:+6.1f}(a={ld['alive']},fs={ld['false_starts']}) "
                f"sh04={sh['net']:+6.1f}(a={sh['alive']:.1f},st={sh['startups']:.1f},fs={sh['false_starts']:.1f}) "
                f"long={lg['net']:+6.1f}(a={lg['alive']:.1f},st={lg['startups']:.1f},fs={lg['false_starts']:.1f}) "
                f"orc={oc['net']:+6.1f}(a={oc['alive']},st={oc['startups']},act={oc['active_frac']:.2f}) | "
                f"dLS={r['delta_long_minus_short_net']:+5.1f} excl5={r['delta_long_minus_short_excl_tail5s']:+5.1f} "
                f"strip={ab['long_minus_stripped_net']:+5.1f} fake={ab['long_fake_clear_max_net_diff']:.4f}"
            )
        if sp == "dev_ge60":
            m1 = blk["mean"]
            m2 = blk["mean_excl_track12_bwv988"]
            print(f"  [MEAN all 5 ] rest={m1['always_rest']['net']:+6.2f} on={m1['always_on']['net']:+6.2f} loud={m1['current_loudness']['net']:+6.2f} sh04={m1['short_0.4s']['net']:+6.2f} long={m1['long_raw']['net']:+6.2f} orc={m1['oracle_dp']['net']:+6.2f} dLS={m1['delta_long_minus_short_net']:+5.2f} wins={m1['long_wins_vs_short']}")
            print(f"  [MEAN excl12] rest={m2['always_rest']['net']:+6.2f} on={m2['always_on']['net']:+6.2f} loud={m2['current_loudness']['net']:+6.2f} sh04={m2['short_0.4s']['net']:+6.2f} long={m2['long_raw']['net']:+6.2f} orc={m2['oracle_dp']['net']:+6.2f} dLS={m2['delta_long_minus_short_net']:+5.2f} wins={m2['long_wins_vs_short']}")
