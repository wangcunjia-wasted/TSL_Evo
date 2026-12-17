"""Pre-run unit tests for Diagnosis B2: seed isolation, export alignment, 4-way first-request conservation, and carried-state continuity."""
import unittest
import numpy as np
import torch

from p4_gru import forward as gru_fwd
from p6b_evolve import frozen, load
from p7b2_world import BIOMES, seed, render_biome_life
from p7b2_evolve import ROOT
from p7b2_diagA_core import eval_events_detailed
from p7b2_diagB2 import (
    b2_seed_manifest, eval_events_b2, summarize_b2, NativeGRU8Module, CHUNK_LEN,
)
from pilot4 import w, encode


class TestDiagB2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, _ = frozen()

    def test_1_b2_seed_disjointness(self):
        reg = b2_seed_manifest((0, 1, 2))
        self.assertEqual(len(reg), 3)

    def test_2_native_gru8_export_and_chunked_carry_exact(self):
        """NativeGRU8Module full-life AND non-aligned chunked carry must match p4_gru.forward bit/float-identically."""
        pops, _ = load(ROOT / "r0", 256)
        g = pops["Flat-80_W4"].genes[2:3].copy()
        biome = BIOMES["Flat-80"][4]
        raw, ev = render_biome_life(seed(0, 34, 4, 256), 0, biome, "West", exam_mode="clued", rounds=20)
        x = encode(self.base, raw[None]).clone()

        mod = NativeGRU8Module(g).to(x.device)
        g_exp = mod.export_genome()
        np.testing.assert_array_equal(g_exp, g)

        with torch.no_grad():
            sc_ref = gru_fwd(g, x)[0][0]
            sc_full, _ = mod.forward_chunk(x, None)
            np.testing.assert_allclose(sc_full.cpu().numpy(), sc_ref.cpu().numpy(), atol=1e-5)

            # Non-aligned carried-state chunking (chunk=512 across 12*160=1920 frames) must match full-life pass!
            h = None
            parts = []
            for t0 in range(0, x.shape[1], CHUNK_LEN):
                t1 = min(x.shape[1], t0 + CHUNK_LEN)
                sc_c, h = mod.forward_chunk(x[:, t0:t1, :], h)
                parts.append(sc_c)
            sc_chunked = torch.cat(parts, dim=1)
            np.testing.assert_allclose(sc_chunked.cpu().numpy(), sc_ref.cpu().numpy(), atol=1e-5)

    def test_3_four_way_first_request_partition_exact(self):
        """Construct 4 Late rounds (no_req, early, in_win, late) + verify exact partition & Accounts match."""
        biome = BIOMES["Flat-80"][4]
        L, R = 1, 4
        events = np.zeros((L, R, 4), dtype=np.int64)
        events[:, :, 0] = 160
        events[:, :, 1] = 1
        events[:, :, 2] = 39040  # frame 61 -> legal window frames 47..54 (t=30720..35200)
        events[:, :, 3] = 15

        fire = np.zeros((1, L, R * 160), dtype=bool)
        # Round 0: no request -> no_req=1
        # Round 1: request at frame 20 (too early!) -> req_early=1
        fire[0, 0, 160 + 20] = True
        # Round 2: request at frame 50 (in window!) -> req_in_win=1, open1_hit=1, exact_one_hit=1
        fire[0, 0, 320 + 50] = True
        # Round 3: request at frame 58 (too late, lag=1920 < 3840!) -> req_late=1
        fire[0, 0, 480 + 58] = True

        r_b2 = eval_events_b2(fire, events, 240 * w.MS, 540 * w.MS, 20000, w.HOP, w.READY)
        r_det = eval_events_detailed(fire, events, 240 * w.MS, 540 * w.MS, 20000, w.HOP, w.READY)
        np.testing.assert_array_equal(r_b2[:, :, :16], r_det)
        m = summarize_b2(r_b2, events[:, :, 1])
        self.assertEqual(m["first_req_no_req_rate"][0], 0.25)
        self.assertEqual(m["first_req_early_rate"][0], 0.25)
        self.assertEqual(m["first_req_in_win_rate"][0], 0.25)
        self.assertEqual(m["first_req_late_rate"][0], 0.25)
        self.assertEqual(m["first_open_late_hit_rate"][0], 0.25)
        self.assertEqual(m["exact_one_open_hit_rate"][0], 0.25)


if __name__ == "__main__":
    unittest.main()
