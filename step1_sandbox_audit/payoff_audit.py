"""Step 1A Sandbox Audit v2: 3-Exam Cross-Check + Ecological Niches + Real Bankruptcy Survival.

Implements both Gemini §9.2 and GPT §10.1-10.4 checks across 2,000 lifetimes x 100 i.i.d. trials:
  Exam 1 (Clued):             Early(25%) -> cue 0, Late(25%) -> cue 1, Empty(50%) -> cue 2
  Exam 2 (Early-Late-Swap):   Empty locations & food-cue identity preserved, Early/Late randomly
                              reshuffled 50/50 among food trials (isolates pure temporal memory!)
  Exam 3 (Independent):       All 3 cues drawn independently from (0.25, 0.25, 0.50)

Also reports BOTH:
  - Fixed-100-trial mean net energy per trial (+ empirical 95% quantile interval)
  - True mid-life survival rate with initial energy E0 = 20.0 (instant death if E <= 0 mid-life)
"""

import json
from pathlib import Path
import numpy as np

PROBS = (0.25, 0.25, 0.50)  # (Early, Late, Empty/Decoy)
REWARD = 10.0
OPEN_COST = 4.5
BMR = 1.0
INIT_ENERGY = 20.0
TRIALS_PER_LIFE = 100
N_LIFETIMES = 2000
SEED_OUTCOME = 20261212
SEED_SWAP = 20261213


def simulate_three_exams():
    rng = np.random.default_rng(SEED_OUTCOME)
    outcomes = rng.choice(3, size=(N_LIFETIMES, TRIALS_PER_LIFE), p=PROBS)
    cues_clued = outcomes.copy()
    cues_indep = rng.choice(3, size=(N_LIFETIMES, TRIALS_PER_LIFE), p=PROBS)

    # Exam 2 (Early-Late-Swapped): preserve empty positions (cue==2 iff outcome==2),
    # draw uniform {0, 1} independently for food trials (matching GPT §10.4!)
    rng_sw = np.random.default_rng(SEED_SWAP)
    rand_01 = rng_sw.integers(0, 2, size=outcomes.shape)
    cues_swap = np.where(outcomes == 2, 2, rand_01)
    return outcomes, cues_clued, cues_swap, cues_indep


def eval_net_and_survival(oe: np.ndarray, ol: np.ndarray, outcomes: np.ndarray, reflex_miss: bool = False):
    """Evaluate fixed-100-trial net/trial AND true mid-life bankruptcy survival (E0=20.0).

    Strict within-trial accounting order:
      1. Pay BMR (-1.0) -> check death
      2. If open Early: pay OPEN_COST (-4.5) -> check death -> if outcome==0 (and not reflex_miss), gain REWARD (+10.0)
      3. If open Late:  pay OPEN_COST (-4.5) -> check death -> if outcome==1 (and not reflex_miss), gain REWARD (+10.0)
    """
    if reflex_miss:
        caught = np.zeros_like(outcomes, dtype=float)
    else:
        caught = (oe & (outcomes == 0)).astype(float) + (ol & (outcomes == 1)).astype(float)
    opens = oe.astype(float) + ol.astype(float)
    net = REWARD * caught - OPEN_COST * opens - BMR
    life_means = net.mean(axis=1)

    # Exact sequential bankruptcy check with E0 = INIT_ENERGY
    energy = np.full(outcomes.shape[0], INIT_ENERGY, dtype=np.float64)
    alive = np.ones(outcomes.shape[0], dtype=bool)
    for t in range(outcomes.shape[1]):
        energy = np.where(alive, energy - BMR, energy)
        alive &= (energy > 0.0)
        # Early window action
        e_act = alive & oe[:, t]
        energy = np.where(e_act, energy - OPEN_COST, energy)
        alive &= (energy > 0.0)
        if not reflex_miss:
            e_hit = alive & e_act & (outcomes[:, t] == 0)
            energy = np.where(e_hit, energy + REWARD, energy)
        # Late window action
        l_act = alive & ol[:, t]
        energy = np.where(l_act, energy - OPEN_COST, energy)
        alive &= (energy > 0.0)
        if not reflex_miss:
            l_hit = alive & l_act & (outcomes[:, t] == 1)
            energy = np.where(l_hit, energy + REWARD, energy)

    lo, hi = np.quantile(life_means, [0.025, 0.975])
    return {
        "mean_net": round(float(life_means.mean()), 4),
        "q95": [round(float(lo), 4), round(float(hi), 4)],
        "pos_end_pct": round(float(np.mean(life_means > 0) * 100.0), 2),
        "survival_pct": round(float(np.mean(alive) * 100.0), 2),
    }


def run_strategy(name, cues, outcomes, rng):
    reflex_miss = False
    if name == "Never-Open (Cue-Blind Opt)":
        oe = np.zeros_like(outcomes, dtype=bool)
        ol = np.zeros_like(outcomes, dtype=bool)
    elif name == "Always-Both (Blind Sweep)":
        oe = np.ones_like(outcomes, dtype=bool)
        ol = np.ones_like(outcomes, dtype=bool)
    elif name == "Time-And-Absence (No Cue ID)":
        oe = np.zeros_like(outcomes, dtype=bool)
        ol = (outcomes != 0)
    elif name == "Pure-Reflex (300ms Warmup Miss)":
        oe = (outcomes == 0)
        ol = (outcomes == 1)
        reflex_miss = True
    elif name == "Specialist (Early-Only Cue)":
        oe = (cues == 0)
        ol = np.zeros_like(outcomes, dtype=bool)
    elif name == "1-Bit Opportunist (Food->Early,Miss->Late)":
        # Knows Food (cue in {0,1}) vs Empty (cue==2), ignores Early vs Late!
        has_food = (cues != 2)
        oe = has_food
        ol = has_food & (outcomes != 0)
    elif name == "Full Cue-Memory (80% Acc)":
        wrong = rng.random(cues.shape) < 0.20
        shift = rng.integers(1, 3, size=cues.shape)
        perc = np.where(wrong, (cues + shift) % 3, cues)
        oe = (perc == 0)
        ol = (perc == 1)
    elif name == "Full Cue-Memory (Perfect)":
        oe = (cues == 0)
        ol = (cues == 1)
    else:
        raise ValueError(name)
    return eval_net_and_survival(oe, ol, outcomes, reflex_miss=reflex_miss)


def main():
    outcomes, cues_clued, cues_swap, cues_indep = simulate_three_exams()
    rng = np.random.default_rng(20261214)

    # Audit empirical conditional probabilities in Exam 2 (Swap) and Exam 3 (Independent)
    swap_cond = {
        f"cue_{c}": [round(float(np.mean(outcomes[cues_swap == c] == o)), 4) for o in (0, 1, 2)]
        for c in (0, 1, 2)
    }
    indep_cond = {
        f"cue_{c}": [round(float(np.mean(outcomes[cues_indep == c] == o)), 4) for o in (0, 1, 2)]
        for c in (0, 1, 2)
    }

    strategies = [
        "Never-Open (Cue-Blind Opt)",
        "Always-Both (Blind Sweep)",
        "Time-And-Absence (No Cue ID)",
        "Pure-Reflex (300ms Warmup Miss)",
        "Specialist (Early-Only Cue)",
        "1-Bit Opportunist (Food->Early,Miss->Late)",
        "Full Cue-Memory (80% Acc)",
        "Full Cue-Memory (Perfect)",
    ]

    print(f"Exam 2 (Early-Late-Swap) P(out|cue): {swap_cond}")
    print(f"Exam 3 (Independent)     P(out|cue): {indep_cond}\n")
    print(f"{'Strategy':42s} | {'Ex1 Clued (Surv%)':22s} | {'Ex2 Swap (Surv%)':22s} | {'Ex3 Indep (Surv%)':22s} | {'Temporal Δ(1-2)':15s}")
    print("-" * 136)

    rows = []
    for st in strategies:
        r1 = run_strategy(st, cues_clued, outcomes, rng)
        r2 = run_strategy(st, cues_swap, outcomes, rng)
        r3 = run_strategy(st, cues_indep, outcomes, rng)
        delta_temp = round(r1["mean_net"] - r2["mean_net"], 4)
        delta_food = round(r2["mean_net"] - r3["mean_net"], 4)
        rows.append({"strategy": st, "clued": r1, "swap": r2, "indep": r3,
                     "temporal_value_1_minus_2": delta_temp, "food_id_value_2_minus_3": delta_food})
        print(
            f"{st:42s} | "
            f"{r1['mean_net']:+6.3f} ({r1['survival_pct']:5.1f}% surv) | "
            f"{r2['mean_net']:+6.3f} ({r2['survival_pct']:5.1f}% surv) | "
            f"{r3['mean_net']:+6.3f} ({r3['survival_pct']:5.1f}% surv) | "
            f"{delta_temp:+7.4f}"
        )

    out_path = Path(r"D:\Python_Project\TSL_Evo\step1_sandbox_audit\payoff_audit_v2.json")
    out_path.write_text(json.dumps({
        "params": {"PROBS": list(PROBS), "REWARD": REWARD, "OPEN_COST": OPEN_COST, "BMR": BMR,
                   "INIT_ENERGY": INIT_ENERGY, "TRIALS_PER_LIFE": TRIALS_PER_LIFE, "N_LIFETIMES": N_LIFETIMES},
        "swap_cond": swap_cond,
        "indep_cond": indep_cond,
        "rows": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
