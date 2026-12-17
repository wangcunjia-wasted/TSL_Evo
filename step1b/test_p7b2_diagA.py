"""5 mandatory pre-run regression tests for Pilot 7B-2 Diagnosis A (GPT §51.3)."""
import unittest
import numpy as np
import torch

from p3_core import accounts
from p4_gru import forward as gru_fwd
from p6_physics import Trace, UNIT, net, trace
from p6b_evolve import frozen, load, sweep, clip
from p7b2_world import BIOMES, seed, render_biome_life
from p7b2_evolve import ROOT
from p7b2_exams import replay_events_biome
from p7b2_diagA_core import (
    seed_registry_table, eval_events_detailed, summarize_detailed, eval_cooldown_battery,
    native_readout_torch, compute_m_reset, release_chime_counterfactual_life,
    make_plan_for_gen, replay_pond_step, DIAG_A_KINDS, PRIOR_USED_KINDS,
)
from pilot4 import w, encode, Sound


class TestDiagA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, _ = frozen()

    def test_1_native_readout_alignment_and_zero_wmem_invariance(self):
        """§51.3 Check 1: Original weights reproduce parent ledger bit-for-bit; zeroing W_mem ignores controller state."""
        pops, _ = load(ROOT / "r0", 256)
        g = pops["Flat-80_W4"].genes[2:3].copy()  # seat#3
        biome = BIOMES["Flat-80"][4]
        raw, ev = render_biome_life(seed(0, 24, 4, 256), 0, biome, "West", exam_mode="clued", rounds=20)
        x = encode(self.base, raw[None])  # (1, T, 24)
        sc_ref, m = gru_fwd(g, x)

        p = torch.as_tensor(g[0], device=x.device, dtype=torch.float32)
        sc_torch = native_readout_torch(
            x, m[0], p[:192].view(8, 24), p[192:200], p[200:208], p[208], p[209:273].view(8, 8)
        )
        np.testing.assert_allclose(sc_torch.cpu().numpy(), sc_ref[0].cpu().numpy(), atol=1e-6)

        # Bit-exact ledger match with p3_core.accounts
        fire = (sc_torch.cpu().numpy() > 0)[None]
        ev_arr = ev[None]
        det = eval_events_detailed(fire, ev_arr, biome.warm_ms * w.MS, biome.end_ms * w.MS, int(round(biome.cost * 10000)), w.HOP, w.READY)
        ref = accounts(fire, ev_arr[:, :, 1], ev_arr[:, :, 2], biome.warm_ms * w.MS, biome.end_ms * w.MS, int(round(biome.cost * 10000)), 160, w.HOP, w.READY)
        np.testing.assert_array_equal(det[:, :, :9], ref)

        # Zeroing W_mem -> perturbing m arbitrarily must NOT change readout at all!
        w_mem_zero = torch.zeros((8, 8), device=x.device, dtype=torch.float32)
        sc_z1 = native_readout_torch(x, m[0], p[:192].view(8, 24), p[192:200], p[200:208], p[208], w_mem_zero)
        sc_z2 = native_readout_torch(x, m[0] * 0.0 + 3.14, p[:192].view(8, 24), p[192:200], p[200:208], p[208], w_mem_zero)
        np.testing.assert_array_equal(sc_z1.cpu().numpy(), sc_z2.cpu().numpy())

        # Also verify compute_m_reset matches single-step GRU formula on frame 0 identically to full GRU!
        m_rst = compute_m_reset(g, x)
        np.testing.assert_allclose(m_rst[:, 0, :].cpu().numpy(), m[0, :, 0, :].cpu().numpy(), atol=1e-6)

    def test_2_three_constructed_cases_and_cooldown_invariance(self):
        """§51.3 Check 2: Continuous requests, single in-window request, full silence + cooldown invariance of first-req."""
        biome = BIOMES["Flat-80"][4]  # warm=240ms, end=540ms, cost=2.0, late_s=1.84s
        # 1 life, 10 rounds, ALL Late (y=1), onset=15 (600ms), rel = 15*640 + 1.84*16000 = 39040 samples (=61.0 frames -> 2440ms)
        # Legal window before rel=39040: [39040-8640, 39040-3840] = [30400, 35200] samples -> frames 47..54 (t = 48*640=30720 .. 55*640=35200)
        L, R = 1, 10
        events = np.zeros((L, R, 4), dtype=np.int64)
        events[:, :, 0] = 160
        events[:, :, 1] = 1
        events[:, :, 2] = 39040
        events[:, :, 3] = 15

        fire = np.zeros((3, L, R * 160), dtype=bool)
        # Case 0: continuous requests starting at onset+5 (frame 20 -> t=21*640=13440ms=840ms) through frame 56 ->
        #   under 600ms cooldown (15 frames): opens at frames 20 (t=13440), 35 (t=23040), 50 (t=32640 -> lag=6400 in [3840,8640] -> 3rd-open HIT!)
        #   under 480ms cooldown (12 frames): opens at frames 20, 32, 44 (t=28800, lag=10240), 56 (t=36480, lag=2560) -> MISS!
        for j in range(R):
            st = j * 160
            fire[0, 0, st + 20 : st + 57] = True
            # Case 1: single raw request right in window at frame 50 (t=32640 -> lag=6400=400ms in [240,540ms]!)
            fire[1, 0, st + 50] = True
            # Case 2: full silence (all False)

        bat = eval_cooldown_battery(fire, events, biome, cooldowns_ms=(480, 600, 720))
        # Check Case 0 (continuous requests):
        self.assertEqual(bat["600"]["late_recall"][0], 1.0)
        self.assertEqual(bat["600"]["first_open_late_hit_rate"][0], 0.0)
        self.assertEqual(bat["600"]["first_req_in_window_rate"][0], 0.0)
        self.assertEqual(bat["600"]["third_open_hit_share"][0], 1.0)
        self.assertEqual(bat["600"]["b2b600_of_third_share"][0], 1.0)
        # Changing cooldown breaks Case 0's 3rd-open hits, while leaving first_req_in_window_rate IDENTICAL (0.0)!
        self.assertEqual(bat["480"]["late_recall"][0], 0.0)
        self.assertEqual(bat["480"]["first_req_in_window_rate"][0], 0.0)
        self.assertEqual(bat["720"]["first_req_in_window_rate"][0], 0.0)

        # Check Case 1 (single in-window request): hits on ALL cooldowns, 1st-req = 1.0, 1st-open = 1.0, exact-1-open = 1.0!
        for cd in ("480", "600", "720"):
            self.assertEqual(bat[cd]["late_recall"][1], 1.0)
            self.assertEqual(bat[cd]["first_req_in_window_rate"][1], 1.0)
            self.assertEqual(bat[cd]["first_open_late_hit_rate"][1], 1.0)
            self.assertEqual(bat[cd]["exact_one_open_hit_rate"][1], 1.0)
            self.assertEqual(bat[cd]["opens_per_late"][1], 1.0)

        # Check Case 2 (full silence): zero hits, zero opens, net = -1.0!
        for cd in ("480", "600", "720"):
            self.assertEqual(bat[cd]["late_recall"][2], 0.0)
            self.assertEqual(bat[cd]["first_req_in_window_rate"][2], 0.0)
            self.assertEqual(bat[cd]["solo_net"][2], -1.0)

    def test_3_fixed_and_variable_events_and_release_chime_prefix(self):
        """§51.3 Check 3: Fixed matches accounts, variable-length matches replay_events_biome, no-chime prefix diff == 0."""
        pops, _ = load(ROOT / "r2", 256)
        g = pops["Flat-36_W4"].genes[3:4].copy()  # r2 seat#4
        biome = BIOMES["Flat-36"][4]

        # Variable-length jittered life (140 / 180 frames per round!)
        raw_v, ev_v = render_biome_life(seed(2, 27, 4, 256), 0, biome, "West", exam_mode="clued", rounds=20, jitter=True)
        self.assertTrue(np.any(ev_v[:, 0] == 140) and np.any(ev_v[:, 0] == 180))
        x_v = encode(self.base, raw_v[None])
        fire_v = (gru_fwd(g, x_v)[0] > 0).cpu().numpy()  # (1, 1, T_var)
        det_v = eval_events_detailed(fire_v, ev_v[None], biome.warm_ms * w.MS, biome.end_ms * w.MS, 20000, w.HOP, w.READY)
        ref_v = replay_events_biome(fire_v[0, 0], ev_v, biome)
        np.testing.assert_array_equal(det_v[0, 0, :9], ref_v)

        # Release-chime counterfactual: zero diff before rel on x(t), m(t), and score(t)!
        cf = release_chime_counterfactual_life(self.base, g, seed(2, 33, 4, 256), 0, biome, "West", rounds=30, max_late_targets=5)
        self.assertGreater(cf["n_late_forked"], 0)
        self.assertLessEqual(cf["max_pre_x_diff"], 1e-6)
        self.assertLessEqual(cf["max_pre_m_diff"], 1e-6)
        self.assertLessEqual(cf["max_pre_sc_diff"], 1e-6)

    def test_4_pond_selection_tie_loss_and_two_step_lineage(self):
        """§51.3 Check 4: Exact tie does not replace; beating parent but losing to peer does not win; 2-step wins trace back."""
        # Synthetic Trace for 56 candidates (8 parents + 48 children), 1 life, 10 rounds, energy=80, price=2.0
        L, R = 1, 10
        hit = np.zeros((56, L, R), dtype=np.int8)
        pre = np.zeros((56, L, R), dtype=np.int16)
        post = np.zeros((56, L, R), dtype=np.int16)
        # Slot 0: parent (idx 0) has 2 hits, 2 pre opens;
        #   Case A: candidate idx 8 (slot 0, 1st child) has IDENTICAL 2 hits, 2 pre opens (EXACT TIE!)
        hit[0, 0, :2] = 1; pre[0, 0, :2] = 1
        hit[8, 0, :2] = 1; pre[8, 0, :2] = 1
        #   Case B: slot 1: parent (idx 1) silent; target idx 14 has 1 hit/1 open (beats parent!);
        #           peer idx 15 has 3 hits/3 opens (beats target!)
        hit[14, 0, 0] = 1; pre[14, 0, 0] = 1
        hit[15, 0, :3] = 1; pre[15, 0, :3] = 1
        #   Case C: slot 2: parent (idx 2) silent; target idx 20 has 4 hits/4 opens (wins cleanly!)
        hit[20, 0, :4] = 1; pre[20, 0, :4] = 1

        fired = np.zeros((56, L, R), dtype=np.int8)
        tr = Trace(fired=fired, hit=hit, pre=pre, post=post)
        plan = make_plan_for_gen(999111)
        sel, pays, gains, _, _ = sweep(tr, 2.0, 80, plan)
        # Case A (tie): gain == 0 -> parent 0 MUST stay!
        self.assertEqual(int(gains[0]), 0)
        self.assertEqual(int(sel[0]), 0)
        # Case B (target beats parent, loses to peer 15): target 14 MUST NOT win; peer 15 wins!
        self.assertGreater(int(pays[14].sum()), int(pays[1].sum()))
        self.assertEqual(int(sel[1]), 15)
        # Case C (target 20 beats parent & all peers): target 20 wins!
        self.assertEqual(int(sel[2]), 20)

        # Case D: Genuine 2-step consecutive sweep lineage (step 1 slot 2 won by child 20 -> becomes step 2 parent 2 -> beaten by step 2 child 21!)
        lin = [f"orig_s{i}" for i in range(8)]
        lin_after_s1 = [lin[i] if sel[i] == i else f"{lin[i]}->s1_c{sel[i]}" for i in range(8)]
        self.assertEqual(lin_after_s1[2], "orig_s2->s1_c20")
        # Step 2: new parent 2 inherits 4 hits/4 opens; child 21 (slot 2's 2nd child) achieves 6 hits/6 opens!
        hit2 = np.zeros((56, L, R), dtype=np.int8)
        pre2 = np.zeros((56, L, R), dtype=np.int16)
        post2 = np.zeros((56, L, R), dtype=np.int16)
        hit2[2, 0, :4] = 1; pre2[2, 0, :4] = 1
        hit2[21, 0, :6] = 1; pre2[21, 0, :6] = 1
        sel2, _, gains2, _, _ = sweep(Trace(fired=fired, hit=hit2, pre=pre2, post=post2), 2.0, 80, make_plan_for_gen(999222))
        self.assertGreater(int(gains2[2]), 0)
        self.assertEqual(int(sel2[2]), 21)
        lin_after_s2 = [lin_after_s1[i] if sel2[i] == i else f"{lin_after_s1[i]}->s2_c{sel2[i]}" for i in range(8)]
        self.assertEqual(lin_after_s2[2], "orig_s2->s1_c20->s2_c21")

    def test_5_seed_isolation_manifest(self):
        """§51.3 Check 5: All Diagnosis A seeds disjoint from prior Pilot 7B-2 seeds (kinds 0..22) and sealed 610199."""
        reg = seed_registry_table((0, 1, 2))
        self.assertEqual(len(reg), 3)
        self.assertTrue(set(DIAG_A_KINDS).isdisjoint(set(PRIOR_USED_KINDS)))
        for rep_map in reg.values():
            for entry in rep_map.values():
                self.assertNotEqual(entry["seed"], 610199)


if __name__ == "__main__":
    unittest.main()
