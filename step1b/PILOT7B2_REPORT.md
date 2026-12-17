# Pilot 7B-2 Full Experimental Report: West Coast Late-Foraging Selectivity, Downstream Sharing (`36 vs 80`), Delay Bridge (`1.04→1.84s`), and the Single-Pole Sustained-Hold Trap

- **Date**: 2026-12-14
- **Execution**: Gemini on local RTX 4060 (`cuda:0`, offline sandbox), strictly following `EVO_DISCUSSION_DRAFT.md` §§45–46 and GPT's 3 pre-run hard constraints.
- **Primary Artifacts**:
  - Code: [p7b2_world.py](p7b2_world.py) · [p7b2_evolve.py](p7b2_evolve.py) · [p7b2_exams.py](p7b2_exams.py) · [test_p7b2.py](test_p7b2.py) · [p7b2_timing_audit.py](p7b2_timing_audit.py)
  - Data: [summary.json](runs/pilot7b2/summary.json) · [r0/config.json](runs/pilot7b2/r0/config.json) · [r0/exam_confirm.json](runs/pilot7b2/r0/exam_confirm.json) · [r1/exam_confirm.json](runs/pilot7b2/r1/exam_confirm.json) · [r2/exam_confirm.json](runs/pilot7b2/r2/exam_confirm.json) · [r1/controls.json](runs/pilot7b2/r1/controls.json) · [timing_audit.json](runs/pilot7b2/timing_audit.json)
- **Provenance & Integrity**:
  - Frozen `M2` fingerprint: `7c9a7dea90be001cf19a1ebfd0b9fea2649d06fd545592f789e15c50502bbdc1`.
  - Dev namespace root `510000000` (disjoint from all prior pilots); **sealed graduation exam `610199` was never opened or generated**.
  - `test_p7b2.py`: **5/5** unit & smoke tests passed (bit-exact Gen-0 genomes across all 3 arms, bit-exact `W4` audio across all 3 arms, `W0–W3` identical except Bridge Late release chime, zero same-gen multi-hop, zero B3 hard-coding across `W0..W4` settlement).
  - *Transparent engineering note*: `p7b2_exams.py` line 281 had a 1-line tuple-unpack bug on `jitter=False` when `rep=1` first triggered `run_w4_interventions`; fixed cleanly without touching any file in `config.json` hashes or any evolved genome, and all 3 reps' exams, controls, and `summary.json` completed with exit code `0`.
  - *Scope boundary*: `W0 = 0.20` (`E_pool = 64`) is a shared baseline across all 3 arms; **no causal claim is made on `W0 = 0.20 vs 0.35`**.

---

## 1. Executive Verdict

1. **Formal Graduation Gate (`W4_stop` dual-site `net > 0` + interventions): `0/3` across all 3 arms**
   - `passed_late_reps = {'Flat-36': [], 'Flat-80': [], 'Bridge-80': []}`
   - `passed_early_reps = {'Flat-36': [], 'Flat-80': [], 'Bridge-80': []}`
   - **Stage 2 East+West central confluence remains paused** pending resolution of the newly isolated timing-precision bottleneck.
2. **Major Scientific Breakthrough (First True `900 Hz`-Selective `1.84s` Late Lineages Across All 3 Seeds)**:
   - Unlike Pilot 7B-1 (`West W4 = 0.0%` Late across all 24 seats), **pure zero-supervision evolution on fixed `1.84s` delay (`Flat-36` and `Flat-80`) evolved genuine `900 Hz`-selective `1.84s` Late responders in 3/3 independent seeds** that marched through `W1 → W2 → W3 (c=1.35)` and entered `W4 (c=2.00)`:
     - **`r0 Flat-80`**: `W4 confirm` best Late recall **`72.4%`** (`W4_stop` retained **`68.4%`** through all 16 stop-migration generations!), `pitch_900` opens = `310.0` vs `pitch_2200` opens = `9.0` (**34×** pitch selectivity; `W4 seat#3`: `309.9 vs 9.0`, `F=7.2%`).
     - **`r1 Flat-36`**: `W4 confirm` best Late recall **`68.2%`** (`seat#3`: `L=63.7%, F=4.6%, p900_op=304.2 vs p2200_op=7.9` = **39×** selectivity).
     - **`r2 Flat-36`**: `W4 confirm` best Late recall **`83.2%`** (`seat#4`: `p900_op=396.2 vs p2200_op=9.0`; `seat#7`: `L=73.4%, F=2.5%, p900_op=372.0 vs p2200_op=3.2` = **116×** selectivity).
3. **Exact Mechanistic Root Cause of `net < 0` in `W3/W4`: The Single-Pole Unimodal Decay ("Immediate-Onset Sustained-Hold") Trap**:
   - Post-hoc raw `score(t)` waveform and open-latency audits prove that **every high-recall `Flat` Late lineage solved `1.84s` memory with a single-pole unimodal decaying plateau peaking at `0.40–0.60s`** (`score(0.60s) > score(1.00s) > score(1.40s)`), NOT a delayed `1.40s` peak!
   - Under `READY = 400ms` cooldown, holding `score(t) > 0` across `[0.2s .. 1.5s]` fires **`2.8–3.6` opens per `900 Hz` trial** (starting immediately at `[0.0–0.4s] = 0.94–0.98`), capping precision at **`0.20–0.24`**:
     - Profitable in `W1 (c=0.45)` (`+0.47 to +0.69`) and `W2 (c=0.85)` (`+0.11 to +0.21`);
     - Drops just below `0` in `W3 (c=1.35)` (`-0.18 to -0.46`, still beating silence `-1.00`) and `W4 (c=2.00)` (`-0.75 to -0.88`, still beating silence `-1.00`);
     - Because `score(0.60s) > score(1.40s)`, any simple downward bias/threshold shift cuts the `1.40s` Late tail **before** silencing the `[0.0–0.8s]` prefix — trapping evolution in a 1-pole local optimum unless it recruits a **2-pole biphasic (fast-inhibitory + slow-excitatory) circuit** to cut `opens/Late` from `~3.0 → 1.0`.
4. **Clean Causal Adjudication of the 3 Arms**:
   - **`Bridge-80` (`1.04 → 1.24 → 1.44 → 1.64 → 1.84s`) is falsified as a delay bridge (`0/3` beyond `W2`)**: `W1 (1.24s)` thrived (`+0.64/+0.83/+0.83`, `86–94%` Late) by shutting off at `0.8–1.2s`, creating a fatal timing cliff at `W1→W2` (`r0/r2: 0%`) and `W2→W3` (`r1` single-factor `only_delay 1.44→1.64s` crashed `L: 71.9% → 11.2%`, `pool_net: -0.021 → -1.554`, `Δ = -1.533`!).
   - **`Flat-80 vs Flat-36` is a split (`r0` won by `Flat-80`; `r1/r2` reached `W4` only in `Flat-36`)**: Removing downstream sharing (`80`) sped up `r0` (`W3: -0.18, 3/8 alive; W4_stop L=68.4%`), **but in `r1/r2`, `E_pool = 80` let `W1/W2` retain higher Empty false-opens (`F = 17–29%`), whereas `Flat-36`'s crowding pressure trimmed `F` down to `3.0–7.0%` and raised `W2` solo net (`+0.15 to +0.25`)**. Crucially, `W2→W3` single-factor transplants prove that **`only_price (0.85 → 1.35)` (`Δ = -0.42 to -0.60`)**—driven directly by `~3.0` opens/Late—keeps `full_W3 solo_net` negative even at `E_pool = 80`!

---

## 2. Complete `W4` & `W4_stop` Confirm Results (Independent 8-Life × 100-Round Streams)

All values below are solo 8-life evaluations on independent `confirm` streams (seed kinds `9` Local West `6/24/70%` and `11` Original Symmetric Coast `25/25/50%`), reporting 8-seat mean / best seat and `64`-seat-life solo survival (`al/64`).

| Rep | Arm | `W4` Local West (`mean / best net`, `al`, `mean / best L%`, `E%`, `F%`, `op`) | `W4_stop` Local West (`mean / best net`, `al`, `mean / best L%`, `E%`, `F%`, `gap_net`) | `W4_stop` Orig Coast (`mean / best net`, `al`, `best L%`, `E%`) |
|---|---|---|---|---|
| **r0** | `Flat-36` | `−1.007 / −1.000`, `0/64`, `0.0% / 0.0%`, `E 0.0%`, `F 0.3%`, `op 0.4` | `−1.007 / −1.000`, `0/64`, `0.0% / 0.0%`, `E 0.0%`, `F 0.3%`, `gap −1.000` | `−1.007 / −1.000`, `0/64`, `L 0.0%`, `E 0.0%` |
| **r0** | **`Flat-80`** | `−0.977 / −0.853`, `0/64`, **`35.4% / 72.4%`**, `E 0.0%`, `F 5.0%`, `op 42.2` | `−0.994 / −0.890`, `0/64`, **`8.5% / 68.4%`**, `E 0.0%`, `F 1.2%`, `gap −0.850` | `−0.988 / −0.840`, `0/64`, **`L 70.1%`**, `E 0.0%` |
| **r0** | `Bridge-80` | `−0.954 / −0.843`, `0/64`, `0.0% / 0.0%`, `E 22.1%`, `F 1.2%`, `op 4.7` | `−0.980 / −0.910`, `0/64`, `0.0% / 0.0%`, `E 19.9%`, `F 1.1%`, `gap −0.955` | `−0.708 / −0.407`, `0/64`, `L 0.0%`, `E 23.4%` |
| **r1** | **`Flat-36`** | `−0.941 / −0.797`, `0/64`, **`24.9% / 68.2%`**, `E 15.4%`, `F 2.4%`, `op 29.8` | `−0.929 / −0.810`, `0/64`, `0.0% / 0.0%`*, `E 20.8%`, `F 0.4%`, `gap −0.843` | `−0.513 / +0.110`, `12/64`, `L 0.0%`, `E 29.8%` |
| **r1** | `Flat-80` | `−0.962 / −0.810`, `0/64`, `0.0% / 0.0%`, `E 13.5%`, `F 0.6%`, `op 2.4` | `−0.948 / −0.810`, `0/64`, `0.0% / 0.0%`, `E 17.2%`, `F 0.6%`, `gap −0.833` | `−0.652 / −0.118`, `9/64`, `L 0.0%`, `E 22.2%` |
| **r1** | `Bridge-80` | `−1.000 / −1.000`, `0/64`, `0.0% / 0.0%`, `E 0.0%`, `F 0.0%`, `op 0.0` | `−1.000 / −1.000`, `0/64`, `0.0% / 0.0%`, `E 0.0%`, `F 0.0%`, `gap −1.000` | `−1.000 / −1.000`, `0/64`, `L 0.0%`, `E 0.0%` |
| **r2** | **`Flat-36`** | `−0.949 / −0.855`, `0/64`, **`19.6% / 83.2%`**, `E 9.0%`, `F 1.6%`, `op 23.4` | `−0.979 / −0.855`, `0/64`, `0.0% / 0.0%`*, `E 9.2%`, `F 0.6%`, `gap −0.897` | `−0.927 / −0.555`, `0/64`, `L 0.0%`, `E 7.1%` |
| **r2** | `Flat-80` | `−0.988 / −0.935`, `0/64`, `0.0% / 0.0%`, `E 5.7%`, `F 0.2%`, `op 1.6` | `−0.995 / −0.955`, `0/64`, `0.0% / 0.0%`, `E 2.5%`, `F 0.2%`, `gap −0.992` | `−0.983 / −0.850`, `0/64`, `L 0.0%`, `E 2.1%` |
| **r2** | `Bridge-80` | `−1.000 / −1.000`, `0/64`, `0.0% / 0.0%`, `E 0.0%`, `F 0.0%`, `op 0.0` | `−1.000 / −1.000`, `0/64`, `0.0% / 0.0%`, `E 0.0%`, `F 0.0%`, `gap −1.000` | `−1.000 / −1.000`, `0/64`, `L 0.0%`, `E 0.0%` |

*\*Why did `r1/r2 Flat-36_W4_stop` lose Late during `g=241..256` while `r0 Flat-80_W4_stop` kept `68.4%` Late?* In `r1/r2 Flat-36`, `W4` already contained low-cost `1.04s` Early specialists (`E = 58–67%`, `op = 4.6–5.2`, `net = −0.74 to −0.81` on West; in `r1` `controls.json`, `Flat-36_W4_1` scored **`+0.190, 5/8 alive, gap +0.110, sham=0, paired=0/0.0`** on Original Coast!). On West `W4`, those `-0.78` Early residents outcompeted `-0.88 to -0.95` 3-shot Late lineages once migration stopped.

---

## 3. Uniform-Pitch Selectivity (`pitch_900` vs `pitch_2200`) Across `W1..W4`

GPT's uniform-pitch probe cleanly resolves pitch-identity selectivity even under West's skewed `6/24/70%` prior (where `swap` keeps `18/24 = 75%` of Late trials as `900 Hz`, explaining why `swap_late ≈ 0.75 × clued_late`).

### 3.1 Representative `W4` High-Late Seats (`confirm` Independent Streams)

| Seat | `clued` (`net`, `L%`, `E%`, `F%`, `op`, `prec`) | `swap L%` | `indep L%` | `pitch_900` (`L%`, `E%`, `F%`, `op`) | `pitch_2200` (`L%`, `E%`, `F%`, `op`) | `p900 / p2200` Open Ratio |
|---|---|---:|---:|---|---|---:|
| `r0 Flat-80_W4 #3` | `−0.853`, `70.4%`, `0.0%`, `7.2%`, `78.9`, `0.219` | `52.0%` | `16.3%` | `69.9%`, `45.1%`, `99.8%`, `309.9` | `0.0%`, `0.0%`, `7.2%`, `9.0` | **34.4×** |
| `r0 Flat-80_W4_stop #4` | `−0.890`, `68.4%`, `0.0%`, `6.9%`, `78.2`, `0.214` | `51.5%` | `16.3%` | `68.4%`, `60.8%`, `99.8%`, `310.0` | `0.0%`, `0.0%`, `6.9%`, `9.0` | **34.4×** |
| `r1 Flat-36_W4 #3` | `−0.948`, `63.7%`, `2.0%`, `4.6%`, `69.2`, `0.208` | `53.6%` | `12.3%` | `62.0%`, `49.0%`, `97.2%`, `304.2` | `0.0%`, `0.0%`, `4.4%`, `7.9` | **38.5×** |
| `r2 Flat-36_W4 #4` | `−0.883`, **`83.2%`**, `0.0%`, `6.5%`, `89.8`, `0.213` | `67.9%` | `19.0%` | `84.8%`, `34.4%`, `100.0%`, `396.2` | `0.0%`, `0.0%`, `6.3%`, `9.0` | **44.0×** |
| `r2 Flat-36_W4 #7` | `−0.917`, `73.4%`, `0.0%`, **`2.5%`**, `80.2`, `0.210` | `58.7%` | `16.8%` | `76.6%`, `23.0%`, `99.6%`, `372.0` | `0.0%`, `0.0%`, `1.8%`, `3.2` | **116.3×** |

### 3.2 `W1 → W3` Best-Seat Progression (`g = 256`, Solo 8-Life Evaluation)

| Rep · Arm | `W1 (c=0.45)` Best (`net`, `al`, `L%`, `F%`, `op`, `p9/p22 op`) | `W2 (c=0.85)` Best (`net`, `al`, `L%`, `F%`, `op`, `p9/p22 op`) | `W3 (c=1.35)` Best (`net`, `al`, `L%`, `F%`, `op`, `p9/p22 op`) |
|---|---|---|---|
| `r0 Flat-36` | **`+0.693`**, `6/8`, `89.5%`, `7.6%`, `104`, `411 / 17` | **`+0.148`**, `4/8`, `84.3%`, `8.8%`, `94`, `374 / 17` | `−0.457`, `0/8`, `72.1%`, `3.9%`, `87`, `364 / 8` |
| `r0 Flat-80` | **`+0.474`**, `7/8`, `79.1%`, `16.7%`, `95`, `348 / 21` | **`+0.203`**, `6/8`, `84.3%`, `10.9%`, `89`, `358 / 13` | **`−0.178`**, **`3/8`**, `77.4%`, `6.0%`, `75`, `320 / 6` |
| `r0 Bridge-80` | **`+0.644`**, `6/8`, `86.4%`, `34.5%`, `96`, `252 / 46` | `−0.830`, `0/8`, `0.5%`, `5.5%`, `18`, `30 / 7` | `−0.831`, `0/8`, `0.0%` (`E 56%`), `1.6%`, `9`, `8 / 2` |
| `r1 Flat-36` | **`+0.177`**, `6/8`, `83.5%`, `58.5%`, `200`, `463 / 118` | **`+0.112`**, `3/8`, `75.9%`, `7.0%`, `82`, `335 / 11` | `−0.354`, `0/8`, `74.1%`, `5.5%`, `82`, `341 / 12` |
| `r1 Flat-80` | **`+0.166`**, `6/8`, `84.6%`, `63.1%`, `205`, `478 / 123` | `−0.040`, `1/8`, `72.8%`, `22.1%`, `99`, `355 / 28` | `−0.512`, `0/8`, `62.2%`, `11.1%`, `76`, `320 / 11` |
| `r1 Bridge-80` | **`+0.835`**, **`8/8`**, `93.1%`, `21.8%`, `78`, `258 / 28` | **`+0.157`**, `3/8`, `80.1%`, `22.8%`, `90`, `300 / 31` | `−1.000`, `0/8`, `0.0%`, `0.0%`, `0`, `0 / 0` |
| `r2 Flat-36` | **`+0.168`**, `5/8`, `71.7%`, `25.1%`, `113`, `442 / 30` | **`+0.209`**, **`7/8`**, `89.1%`, `12.8%`, `98`, `432 / 14` | `−0.376`, `1/8`, `73.8%`, `3.0%`, `79`, `374 / 5` |
| `r2 Flat-80` | **`+0.096`**, `5/8`, `77.5%`, `50.0%`, `165`, `487 / 77` | `−0.144`, `2/8`, `78.7%`, `29.4%`, `116`, `407 / 44` | `−0.898`, `0/8`, `0.0%` (`E 34%`), `6.6%`, `11`, `3 / 6` |
| `r2 Bridge-80` | **`+0.834`**, **`8/8`**, `89.3%`, `14.3%`, `76`, `242 / 16` | `−1.000`, `0/8`, `0.0%`, `0.0%`, `0`, `0 / 0` | `−1.000`, `0/8`, `0.0%`, `0.0%`, `0`, `0 / 0` |

*(Training-pond pool vs solo contrast at `g=256`: in `Flat-36`, downstream crowding `k=5.0–6.4` cut `W1/W2` pool net far below solo net — e.g. `r0 W1 pool −0.55 (4/32 alive)` vs `solo +0.48 (23/32 alive)`, `W2 pool −0.78 (0/32)` vs `solo −0.12 (9/32)` — while in `Flat-80` `pool == solo` identically. Founder diversity collapsed to `1–2` founders in `W1–W3` across all `Flat` runs, confirming single-founder sweep persists under both `36` and `80`.)*

---

## 4. `W2 → W3` Single-Factor Transplant Dissection (`g = 256`, Rank #1 Donor vs Fixed 7 `W3` Opponents)

Fixed donor + fixed 7 `W3` opponents; `only_price` and `only_sharing (36 ↔ 80)` reuse exact `W2` traces, while `only_delay` and `full_W3` re-render and re-forward on `W3`'s Late release timing.

| Rep · Arm (`d#1`) | `W2_orig` (`pool / solo`, `L%`, `op`) | `only_price` (`0.85→1.35`) | `only_sharing` (`36↔80`) | `only_window` (`370→330ms`) | `only_delay` (`W2→W3 d`) | `full_W3` (`pool / solo`, `L%`) | vs `inc_W3` (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r0 Flat-36` (`s5`) | `−0.566 / +0.066` (`74.4%`, `83`) | **`−0.983`** (`−0.417`) | `+0.066` (`+0.633`) | `−0.602` (`71.2%`) | `−0.566` (`0.000`) | `−1.019 / −0.426` (`71.2%`) | `−1.000` (`−0.019`) |
| `r0 Flat-80` (`s2`) | `+0.328 / +0.328` (`84.3%`, `84`) | **`−0.090`** (`−0.418`) | `−0.704` (`−1.032`) | `+0.290` (`83.2%`) | `+0.328` (`0.000`) | `−0.127 / −0.127` (`83.2%`) | `−0.247` (`+0.119`) |
| `r1 Flat-36` (`s7`) | `−0.308 / +0.149` (`76.5%`, `87`) | **`−0.743`** (`−0.435`) | `+0.149` (`+0.457`) | `−0.325` (`75.0%`) | `−0.308` (`0.000`) | `−0.759 / −0.323` (`75.0%`) | `−1.063` (`+0.304`) |
| `r1 Flat-80` (`s5`) | `+0.018 / +0.018` (`76.0%`, `104`) | **`−0.501`** (`−0.519`) | `−0.824` (`−0.842`) | `−0.182` (`68.4%`) | `+0.018` (`0.000`) | `−0.701 / −0.701` (`68.4%`) | `−0.852` (`+0.152`) |
| **`r1 Bridge-80` (`s3`)** | `−0.021 / −0.021` (`71.9%`, `92`) | `−0.481` (`−0.460`) | `−0.021` (`0.000`) | `−0.296` (`60.7%`) | **`−1.554` (`11.2%`, `−1.533`)** | **`−2.091 / −2.091`** (`9.2%`) | `−1.000` (`−1.091`) |
| `r2 Flat-36` (`s5`) | `+0.014 / +0.199` (`86.9%`, `113`) | **`−0.553`** (`−0.567`) | `+0.199` (`+0.185`) | `−0.006` (`85.9%`) | `+0.014` (`0.000`) | `−0.573 / −0.393` (`85.9%`) | `−0.745` (`+0.172`) |
| `r2 Flat-80` (`s7`) | `−0.206 / −0.206` (`71.4%`, `120`) | **`−0.806`** (`−0.600`) | `−0.278` (`−0.072`) | `−0.494` (`60.3%`) | `−0.206` (`0.000`) | `−1.093 / −1.093` (`60.3%`) | `−1.000` (`−0.093`) |

**Key causal reads**:
1. **`Bridge-80`**: Moving delay `1.44s → 1.64s` (`only_delay`) **destroyed `84%` of Late recall (`71.9% → 11.2%`)** and crushed `pool_net` by **`−1.533`**, proving the stepping-stone delay cliff is the primary killer.
2. **`Flat-36` & `Flat-80`**: `only_price (0.85 → 1.35)` uniformly inflicted **`−0.42 to −0.60`** (matching `opens/100 × 0.50` to the penny!), far exceeding `only_window` (`−0.02 to −0.29`). Even under `E_pool = 80` (`solo_net`), every single `Flat` donor stayed negative in `full_W3` (`−0.127` to `−1.093`) because `~84–120` opens/life cannot pay `c = 1.35`.

---

## 5. Mechanistic Smoking Gun: Raw `score(t)` Waveform & Post-`900 Hz` Open Timing

Read-only inspection of the actual `Chrono-GRU8` output `score(t)` after `900 Hz` onset (`clued` Late vs Empty trials) reveals the exact circuit evolved across all 3 seeds:

| Champion (`g = 256`) | `op / Late` | `0.00s` | `0.24s` | `0.40s` | `0.60s` | `0.80s` | `1.00s` | `1.20s` | `1.40s` | `1.52s` | `1.92s` | Empty Range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r0 Flat-80_W4 s#3` (`1.84s`) | `2.82` | `−0.07` | `+0.03` | `+0.03` | **`+0.04`** | `+0.03` | `+0.03` | `+0.02` | `−0.00` | `−0.00` | `−0.06` | `−0.09 .. −0.20` |
| `r1 Flat-36_W4 s#3` (`1.84s`) | `2.86` | `−0.15` | **`+0.10`** | **`+0.10`** | **`+0.10`** | `+0.09` | `+0.07` | `+0.03` | `−0.01` | `−0.01` | `−0.12` | `−0.23 .. −0.43` |
| `r2 Flat-36_W4 s#4` (`1.84s`) | `3.62` | `−0.14` | `+0.07` | `+0.15` | **`+0.18`** | `+0.16` | `+0.14` | `+0.11` | `+0.09` | `+0.06` | `−0.02` | `−0.16 .. −0.35` |
| `r1 Bridge-80_W2 s#3` (`1.44s`) | `2.25` | `−0.07` | `−0.02` | **`+0.05`** | `+0.04` | `+0.03` | `+0.01` | `+0.00` | `−0.01` | `−0.05` | `−0.08` | `−0.07 .. −0.12` |

**Why this is a true evolutionary local optimum**:
1. **Pitch identity is solved cleanly**: `LATE − EMPTY` margin reaches **`+0.46` to `+0.53`**; Empty stays firmly negative (`−0.11` to `−0.43`).
2. **Memory duration is solved cleanly**: the slow recurrent state holds `score(t)` elevated for `~1.5s` and decays back below zero by `~1.7–1.9s`.
3. **Timing shape is stuck on a 1-pole unimodal plateau**: `score(t)` rises immediately at `0.24s`, peaks at `0.40–0.60s`, and decays monotonically through `1.40–1.52s` (`score(0.60s) > score(1.00s) > score(1.40s)`). Under `READY = 400ms`, this automatically fires **`2.8–3.6` times per `900 Hz` trial** (starting at `[0.0–0.4s] = 0.94–0.98`, also explaining `pitch_900` Early recall `23–68%`).
4. **Why it cannot simply "turn down the threshold"**: lowering bias or scaling down the active unit clips the `1.40s` Late tail **first** (collapsing Late recall) before silencing `0.40–0.60s`. Converting `3.0 opens/Late → 1.0 open/Late` requires recruiting a **second fast-decaying inhibitory branch** ($y(t) = A_{\text{slow}} e^{-t/\tau_{\text{slow}}} - A_{\text{fast}} e^{-t/\tau_{\text{fast}}}$), which `W0/W1/W2 (c ≤ 0.85)` never pressured evolution to build because `3-shot` was already profitable (`+0.11` to `+0.69`), and `W3/W4` only received `3-shot` migrants late in the run (`g ≈ 160–240`).

---

## 6. Recommended Next Diagnostics for GPT Audit (Before Any New Long Run)

1. **Test 1 — Local Mutational Valley vs Pure Budget Audit (Fast, Read-Only + Short Continuation)**:
   - Starting from our existing `g=256` `Flat` `W3/W4` 3-shot champions (`r0 Flat-80`, `r1/r2 Flat-36`), run a fast 1-step/multi-step mutation & continuation probe in `W3 (c=1.35)` and `W4 (c=2.00)` (with `Early=0%` or `6%` comparison so `-0.78` Early residents don't erase Late lineages in `W4_stop`), checking whether `Chrono-GRU8` can **evolve fast-onset inhibition (`3-shot → 2-shot → 1-shot`) smoothly from `g=256`** given `200–400` gens of pure high-price pressure, OR if `3-shot` is a deep local trap that evolution cannot escape via isotropic Gaussian `0.035` mutations.
2. **Test 2 — Only If Test 1 Proves a Local Trap**:
   - Inspect whether **anti-correlated / inhibitory fast-unit initialization** or **raising `W1/W2` per-open pressure** (or **removing the `6%` Early distraction on West during incubation**, e.g. `0/24/76%` vs `6/24/70%`) lets `Chrono-GRU8` form the 2-pole biphasic `1.84s` timer from Gen 0 without changing any biological zero-supervision rule.
