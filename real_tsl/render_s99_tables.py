"""Render Section 99 Branch-1 (§97.2) Markdown tables from saved full JSON ledgers."""
from __future__ import annotations

import json
from pathlib import Path

from wiring_v1 import V1_OUT_DIR

NATIVE = V1_OUT_DIR / "s99_branch1_selection_diag_native.json"
S88 = V1_OUT_DIR / "s99_branch1_selection_diag_s88_contrast.json"
FIX = V1_OUT_DIR / "s99_branch1_fixed_comparison.json"

F6 = "{:+.6f}"
F5 = "{:+.5f}"


def f6(x):
    return F6.format(x)


def f5(x):
    return F5.format(x)


def pct(x):
    return f"{100*x:.1f}%"


def main() -> None:
    nat = json.loads(NATIVE.read_text(encoding="utf-8"))["result"]
    s88 = json.loads(S88.read_text(encoding="utf-8"))["result"]
    fix = json.loads(FIX.read_text(encoding="utf-8"))

    d = nat["domains"]
    eq = nat["equal_domain"]
    s88d = s88["domains"]

    def eq_rate(a, b):
        return 0.5 * (a + b)

    print("### TABLE 99-1: 旧开发集原生连续流损失分解（主表；Deploy_C(0.999)，逐帧均值）")
    print("| 数据 / 域 | 流数 | `n_life` | ready帧占比 | 调用率(全帧) | `U` | `G` | 遗憾 `U−G` | 漏用 | 错用 | 次优 | 最大项 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for dom, lab in (("music_dev", "原生 · 音乐"), ("demand", "原生 · 环境")):
        a = d[dom]
        big = max((("漏用", a["missed_mean"]), ("错用", a["wrong_mean"]), ("次优", a["subopt_mean"])), key=lambda x: x[1])[0]
        print(f"| {lab} | {a['n_streams']} | {a['n_life_total']} | {pct(a['n_ready_total']/a['n_life_total'])} | {pct(a['call_rate_all'])} | {f6(a['U_mean'])} | {f6(a['G_mean'])} | {f6(a['regret_mean'])} | {f6(a['missed_mean'])} | {f6(a['wrong_mean'])} | {f6(a['subopt_mean'])} | {big} |")
    print(f"| 原生 · 两域等权 | 15 | — | {pct(eq_rate(d['music_dev']['n_ready_total']/d['music_dev']['n_life_total'], d['demand']['n_ready_total']/d['demand']['n_life_total']))} | {pct(eq_rate(d['music_dev']['call_rate_all'], d['demand']['call_rate_all']))} | {f6(eq['U_mean'])} | {f6(eq['G_mean'])} | {f6(eq['regret_mean'])} | {f6(eq['missed_mean'])} | {f6(eq['wrong_mean'])} | {f6(eq['subopt_mean'])} | 错用 |")
    for dom, lab in (("music_dev", "§88 工程对照 · 音乐"), ("demand", "§88 工程对照 · 环境")):
        a = s88d[dom]
        big = max((("漏用", a["missed_mean"]), ("错用", a["wrong_mean"]), ("次优", a["subopt_mean"])), key=lambda x: x[1])[0]
        print(f"| {lab} | {a['n_streams']} | {a['n_life_total']} | {pct(a['n_ready_total']/a['n_life_total'])} | {pct(a['call_rate_all'])} | {f6(a['U_mean'])} | {f6(a['G_mean'])} | {f6(a['regret_mean'])} | {f6(a['missed_mean'])} | {f6(a['wrong_mean'])} | {f6(a['subopt_mean'])} | {big} |")
    print()

    for bname, title in (
        ("best_score", "TABLE 99-2: 按决策时「最高分」五分位分箱（池化于各域已调用帧；正值=该帧右侧候选误差更低）"),
        ("rel_gain_10", "TABLE 99-3: 按「最近 10 帧相对收益 rel_gain_10」五分位分箱"),
        ("rel_pred_div", "TABLE 99-4: 按「预测分歧 rel_pred_div」五分位分箱"),
    ):
        print(f"### {title}")
        print("| 域 | 分位 | 范围 [lo, hi) | 调用帧 | 占调用 | 覆盖全帧 | 均值 5 帧收益 `g` | 正收益率 | 错用率 | 受益合计 Σg |")
        print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for dom, lab in (("music_dev", "音乐"), ("demand", "环境")):
            bt = nat["pooled_diag"][dom]["bins"][bname]
            for r in bt["rows"]:
                if r["n_calls"] == 0:
                    continue
                print(f"| {lab} | Q{r['bin']+1} | [{r['lo']:.4g}, {r['hi']:.4g}{']' if r['bin']==len(bt['rows'])-1 else ')'} | {r['n_calls']} | {pct(r['share_of_calls'])} | {pct(r['coverage_of_life_frames'])} | {f5(r['mean_g'])} | {pct(r['pos_rate'])} | {pct(r['wrong_rate'])} | {r['sum_g']:+.2f} |")
        print()

    print("### TABLE 99-5: 按「候选证据数 n_evid」分箱")
    print("| 域 | 证据数 | 调用帧 | 占调用 | 覆盖全帧 | 均值 `g` | 正收益率 | 错用率 | Σg |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for dom, lab in (("music_dev", "音乐"), ("demand", "环境")):
        for r in nat["pooled_diag"][dom]["bins"]["n_evid"]["rows"]:
            if r["n_calls"] == 0:
                continue
            print(f"| {lab} | {r['bin']} | {r['n_calls']} | {pct(r['share_of_calls'])} | {pct(r['coverage_of_life_frames'])} | {f5(r['mean_g'])} | {pct(r['pos_rate'])} | {pct(r['wrong_rate'])} | {r['sum_g']:+.2f} |")
    print()

    print("### TABLE 99-6: 高分负收益检验（已调用帧内，标签 = 实际 5 帧结算收益 g > 0）")
    print("| 域 | AUC 最高分 | AUC rel_gain_10 | AUC rel_gain_3 | AUC win_frac_10 | AUC rel_pred_div | AUC n_evid | 最高分前 10% 阈值 | 该档 n | 该档均值 g | 该档正收益率 | 该档错用率 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dom, lab in (("music_dev", "音乐"), ("demand", "环境")):
        pdg = nat["pooled_diag"][dom]
        a = pdg["auc"]
        ts = pdg["top_score_decile"]
        print(f"| {lab} | {a['best_score']:.4f} | {a['rel_gain_10']:.4f} | {a['rel_gain_3']:.4f} | {a['win_frac_10']:.4f} | {a['rel_pred_div']:.4f} | {a['n_evid_norm']:.4f} | {ts['threshold']:.4f} | {ts['n']} | {f5(ts['mean_g'])} | {pct(ts['pos_rate'])} | {pct(ts['wrong_rate'])} |")
    print()

    print("### TABLE 99-7: 有候选但未调用（漏用侧）的只读诊断")
    print("| 域 | ready 未调用帧 | 漏用 U 合计（每域全流） | 最高分候选 5 帧收益均值 | 最高分候选中正收益占比 | 最高分均值 |")
    print("|---|---:|---:|---:|---:|---:|")
    for dom, lab in (("music_dev", "音乐"), ("demand", "环境")):
        m = nat["pooled_diag"][dom]["missed_with_candidates"]
        print(f"| {lab} | {m['n_frames']} | {m['sum_U']:.2f} | {m['mean_top_g']:+.5f} | {pct(m['top_g_pos_rate'])} | {m['best_score_mean']:+.4f} |")
    print()

    print("### TABLE 99-8: 单改动固定对照（提高调用阈值 `best_score > 0` → `> 0.05`；θ₀/γ/候选池均冻结）")
    print("| 口径 | 基线调用帧 | τ=.05 调用帧 | 基线 `G` | τ 后 `G` | 基线遗憾 | τ 后遗憾 | 遗憾变化 | 错用变化 | 漏用变化 | 相对变化 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dom, lab in (("music_dev", "音乐"), ("demand", "环境")):
        x = fix["domains"][dom]
        b, v = x["baseline"], x["variant_tau005"]
        rel = 100.0 * x["delta_regret_mean"] / b["regret_mean"]
        print(f"| {lab} | {b['n_called']} | {v['n_called']} | {f6(b['G_mean'])} | {f6(v['G_mean'])} | {f6(b['regret_mean'])} | {f6(v['regret_mean'])} | {f6(x['delta_regret_mean'])} | {f6(x['delta_wrong_mean'])} | {f6(x['delta_missed_mean'])} | {rel:+.2f}% |")
    b, v = fix["equal_domain"]["baseline"], fix["equal_domain"]["variant_tau005"]
    print(f"| 两域等权 | — | — | {f6(b['G_mean'])} | {f6(v['G_mean'])} | {f6(b['regret_mean'])} | {f6(v['regret_mean'])} | {f6(fix['equal_domain']['delta_regret_mean'])} | {f6(v['wrong_mean']-b['wrong_mean'])} | {f6(v['missed_mean']-b['missed_mean'])} | {fix['equal_domain']['relative_change_pct']:+.2f}% |")
    print()
    print("- 阈值灵敏度（仅诊断，未用于择优）：音乐基线遗憾 "
          + f"{fix['sensitivity_diagnostic_only']['music_dev']['baseline_regret_mean']:.6f}"
          + "，τ→遗憾 " + ", ".join(f"{k}:{v:.6f}" for k, v in fix["sensitivity_diagnostic_only"]["music_dev"]["tau_to_regret_mean"].items())
          + "；环境基线 " + f"{fix['sensitivity_diagnostic_only']['demand']['baseline_regret_mean']:.6f}"
          + "，τ→遗憾 " + ", ".join(f"{k}:{v:.6f}" for k, v in fix["sensitivity_diagnostic_only"]["demand"]["tau_to_regret_mean"].items()) + "。")
    print()
    print("### META")
    print(f"- native elapsed={json.loads(NATIVE.read_text(encoding='utf-8'))['elapsed_sec']}s peakRSS={json.loads(NATIVE.read_text(encoding='utf-8'))['peak_rss_mb']}MB")
    print(f"- s88 elapsed={json.loads(S88.read_text(encoding='utf-8'))['elapsed_sec']}s peakRSS={json.loads(S88.read_text(encoding='utf-8'))['peak_rss_mb']}MB")


if __name__ == "__main__":
    main()
