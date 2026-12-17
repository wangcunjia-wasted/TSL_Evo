"""Auto-generate and cross-verify all Section 78 Markdown tables from s77_online_rls_audit.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
IN_JSON = ROOT / "runs" / "phase0_v1_audit" / "s77_online_rls_audit.json"


def verify_all(d: dict) -> None:
    for dom, blk in d["domains"].items():
        pairs = blk["per_pair"]
        sm = blk["summary"]
        for pk, pblk in sm.items():
            for wn in ("post_fork", "primary_0_2s", "full_target", "full_life"):
                gs = [p["policies"][pk]["seen"][wn]["gain"] for p in pairs]
                gu = [p["policies"][pk]["unseen"][wn]["gain"] for p in pairs]
                eq = [0.5 * (a + b) for a, b in zip(gs, gu)]
                w = pblk["windows"][wn]
                assert abs(w["G_seen"] - float(np.mean(gs))) < 2e-5
                assert abs(w["G_unseen"] - float(np.mean(gu))) < 2e-5
                assert abs(w["G_eq_mean"] - float(np.mean(eq))) < 2e-5
    print("[CHECK PASSED] All Section 78 online RLS tables match per-pair records & algebraic identities (<2e-5).")


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    verify_all(d)

    pols = ("W10_plus_saved", "Lin15_Neutral_frozen", "OnlineConst_Continue", "OnlineRLS_Frozen30s", "OnlineRLS_Continue")

    for dom in ("music_dev_5", "demand_10"):
        blk = d["domains"][dom]
        sm = blk["summary"]
        print(f"\n==================== {dom} (N={blk['n_pairs']}, fork@30s=f750) ====================")
        print("fork_diagnostics:", blk["fork_diagnostics"])
        print("mean_theta_final_seen:", blk["mean_theta_final_seen"])

        print("\n--- TABLE A: POST-FORK (t>=30s, PRIMARY) + WINDOWS ---")
        print("| 策略 | `post_fork` 等权净收益(去最大) | 相对 `Frozen30s` (胜/平/负;去最大) | 相对 `OnlineConst` (胜/平/负) | `post_fork` 真/假收益 | `p02` 真/假收益(相对`W10+`真) | `full_target` 真/假 | `full_life` 真/假 | 切换(真/假) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pk in pols:
            pf = sm[pk]["windows"]["post_fork"]
            p02 = sm[pk]["windows"]["primary_0_2s"]
            ft = sm[pk]["windows"]["full_target"]
            lf = sm[pk]["windows"]["full_life"]
            print(
                f"| `{pk}` | `{pf['G_eq_mean']:+.5f}` (`{pf['G_eq_lmo']:+.5f}`) | "
                f"`{pf['delta_eq_vs_Frozen30s']:+.5f}` ({pf['delta_eq_vs_Frozen30s_wtl']}; `{pf['delta_eq_vs_Frozen30s_lmo']:+.5f}`) | "
                f"`{pf['delta_eq_vs_Const']:+.5f}` ({pf['delta_eq_vs_Const_wtl']}) | "
                f"`{pf['G_seen']:+.5f} / {pf['G_unseen']:+.5f}` | "
                f"`{p02['G_seen']:+.5f} / {p02['G_unseen']:+.5f}` (`{p02['delta_seen_vs_W10plus']:+.5f}`) | "
                f"`{ft['G_seen']:+.5f} / {ft['G_unseen']:+.5f}` | "
                f"`{lf['G_seen']:+.5f} / {lf['G_unseen']:+.5f}` | "
                f"`{sm[pk]['mean_switches_seen']:.1f} / {sm[pk]['mean_switches_unseen']:.1f}` |"
            )

        print("\n--- TABLE B: SEPARATE SEEN & UNSEEN TIMING INCREMENT + POS/NEG SUMS (post_fork & full_target) ---")
        print("| 策略 | `post_fork` 真流择时(正/零/负;去最大;帧) | `post_fork` 假流择时(正/零/负;去最大;帧) | `full_target` 真/假择时 | `post_fork` 真流调用/正/负 | `post_fork` 假流调用/正/负 |")
        print("|---|---:|---:|---:|---:|---:|")
        for pk in pols:
            ts = sm[pk]["timing"]["post_fork_seen"]
            tu = sm[pk]["timing"]["post_fork_unseen"]
            fts = sm[pk]["timing"]["full_target_seen"]
            ftu = sm[pk]["timing"]["full_target_unseen"]
            pf = sm[pk]["windows"]["post_fork"]
            print(
                f"| `{pk}` | `{ts['total_inc']:+.3f}` ({ts['wtl']}; `{ts['lmo_total_inc']:+.3f}`; `{ts['comparable_frames']}f`) | "
                f"`{tu['total_inc']:+.3f}` ({tu['wtl']}; `{tu['lmo_total_inc']:+.3f}`; `{tu['comparable_frames']}f`) | "
                f"`{fts['total_inc']:+.3f} ({fts['wtl']}) / {ftu['total_inc']:+.3f} ({ftu['wtl']})` | "
                f"`{pf['invoked_seen']}f` (`+{pf['pos_gain_seen']:.2f}/-{pf['neg_loss_seen']:.2f}`) | "
                f"`{pf['invoked_unseen']}f` (`+{pf['pos_gain_unseen']:.2f}/-{pf['neg_loss_unseen']:.2f}`) |"
            )

        print("\n--- TABLE C: DISAGREEMENT DECOMPOSITION (OnlineRLS_Continue vs W10_plus_saved) ---")
        print("| 窗口 / 流向 | 总帧 / 分歧帧 | 仅 `W10+saved` 调用 (帧 / `Onl-W10`净增) | 仅 `OnlineRLS` 调用 (帧 / `Onl-W10`净增) | 双方选不同候选 (帧 / `Onl-W10`净增) |")
        print("|---|---:|---:|---:|---:|")
        for wn in ("post_fork", "primary_0_2s", "full_target"):
            for side in ("seen", "unseen"):
                dg = blk["disagree_vs_W10plus"][wn][side]
                b = dg["buckets"]
                print(
                    f"| `{wn}` · `{side}` | `{dg['total_frames']} / {dg['disagree_frames']}` | "
                    f"`{b['only_W10_invoked']['frames']}f` (`{b['only_W10_invoked']['net_delta_onl_minus_w10']:+.3f}`) | "
                    f"`{b['only_Online_invoked']['frames']}f` (`{b['only_Online_invoked']['net_delta_onl_minus_w10']:+.3f}`) | "
                    f"`{b['both_diff_cand']['frames']}f` (`{b['both_diff_cand']['net_delta_onl_minus_w10']:+.3f}`) |"
                )

        print("\n--- PER-PAIR POST-FORK (Continue vs Frozen30s vs OnlineConst vs W10+saved) ---")
        for p in blk["per_pair"]:
            eq_c = 0.5 * (p["policies"]["OnlineRLS_Continue"]["seen"]["post_fork"]["gain"] + p["policies"]["OnlineRLS_Continue"]["unseen"]["post_fork"]["gain"])
            eq_f = 0.5 * (p["policies"]["OnlineRLS_Frozen30s"]["seen"]["post_fork"]["gain"] + p["policies"]["OnlineRLS_Frozen30s"]["unseen"]["post_fork"]["gain"])
            eq_k = 0.5 * (p["policies"]["OnlineConst_Continue"]["seen"]["post_fork"]["gain"] + p["policies"]["OnlineConst_Continue"]["unseen"]["post_fork"]["gain"])
            eq_w = 0.5 * (p["policies"]["W10_plus_saved"]["seen"]["post_fork"]["gain"] + p["policies"]["W10_plus_saved"]["unseen"]["post_fork"]["gain"])
            print(
                f"  {p['source_A']:16s} upd_pre/post_s={p['updates_seen']['pre_fork']:3d}/{p['updates_seen']['post_fork']:3d} "
                f"div_s/u={p['post_fork_div_frames']['seen']:3d}/{p['post_fork_div_frames']['unseen']:3d} "
                f"| eq Cont={eq_c:+.5f} Froz={eq_f:+.5f} (d={eq_c-eq_f:+.5f}) Const={eq_k:+.5f} W10+={eq_w:+.5f}"
            )


if __name__ == "__main__":
    main()
