import unittest
import numpy as np
from world import (Collector, Action, calibration, scene, render, hear, alternatives,
                   round_step, HOP, MS, CUE, FRAMES, READY, WARM, END, front)
from policies import Listener, DelayedReader


class Spy:
    def __init__(self, action=Action.IDLE):
        self.action = action
        self.calls = 0

    def step(self, observation):
        self.calls += 1
        assert observation.shape == (34,) and not observation.flags.writeable
        assert observation.base is None
        return self.action


class Physics(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((FRAMES,34))

    def test_exact_endpoints(self):
        self.assertEqual((WARM,END,READY),(4800,8000,9600))
        for elapsed, hit in [(4799,False),(4800,True),(4801,True),(7999,True),(8000,True),(8001,False)]:
            a = Collector()
            a.trigger(HOP)
            self.assertEqual(a.release(HOP+elapsed), hit)

    def test_duplicate(self):
        a = Collector()
        a.trigger(0)
        self.assertTrue(a.release(WARM))
        self.assertFalse(a.release(WARM))
        self.assertFalse(a.release(END))
        self.assertEqual(a.energy,25.5)

    def test_cooldown(self):
        a = Collector()
        a.trigger(0)
        self.assertFalse(a.trigger(READY-1))
        self.assertEqual(a.energy,15.5)
        self.assertTrue(a.trigger(READY))
        self.assertEqual(a.energy,11.)

    def test_no_queue(self):
        a = Collector()
        a.trigger(0)
        a.trigger(END)
        self.assertFalse(a.release(END+WARM))
        self.assertEqual(a.opens,1)

    def test_dead_at_tax(self):
        a,watch = Collector(1.), Spy()
        round_step(a,watch,self.frames,10000,0)
        self.assertEqual((a.alive,watch.calls,a.death),(False,0,0))

    def test_dead_at_open(self):
        a,watch = Collector(5.5), Spy(Action.TRIGGER_NOW)
        round_step(a,watch,self.frames,HOP+WARM,0)
        self.assertEqual((a.alive,a.energy,a.death,watch.calls),(False,0,HOP,1))
        with self.assertRaises(ValueError):
            a.release(HOP+WARM)
        round_step(a,watch,self.frames,None,FRAMES*HOP)
        self.assertEqual(watch.calls,1)

    def test_just_alive_reward(self):
        a=Collector(5.51)
        a.metabolism(0)
        a.trigger(0)
        self.assertTrue(a.release(4800))
        self.assertAlmostEqual(a.energy,10.01)

    def test_counterfactual_distinct(self):
        a=Collector(5.5,counterfactual=True)
        a.metabolism(0)
        a.trigger(0)
        self.assertTrue(a.release(WARM))
        self.assertEqual(a.energy,10.)

    def test_time_reversal(self):
        a=Collector()
        a.trigger(640)
        with self.assertRaises(ValueError):
            a.release(639)
        with self.assertRaises(ValueError):
            a.trigger(640.1)

    def test_api(self):
        s=Spy()
        round_step(Collector(),s,self.frames,None,0)
        self.assertEqual(s.calls,FRAMES)
        for bad in (('trigger',99),1,0,None,True,'TRIGGER_NOW'):
            with self.assertRaises(ValueError):
                round_step(Collector(),Spy(bad),self.frames,None,0)

    def test_boundary_cooldown(self):
        a=Collector()
        a.trigger(FRAMES*HOP)
        s=Spy(Action.TRIGGER_NOW)
        round_step(a,s,self.frames,None,FRAMES*HOP)
        # 20 - 4.5 - 1 leaves 14.5. Three accepted commands still leave 1.
        self.assertEqual(a.death,FRAMES*HOP+4*READY)
        self.assertEqual(a.blocked,4*14)

    def test_same_sample_order(self):
        a=Collector()
        events=[]
        round_step(a,Spy(Action.TRIGGER_NOW),self.frames,9*HOP,0,events)
        self.assertEqual([ev[1] for ev in events if ev[0]==9*HOP],['hit','blocked'])


class Hearing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gain,cls.history=calibration(2026,0)
        cls.s=scene(2026,0,0)
        cls.a=alternatives(cls.s,cls.gain,cls.history)

    def test_rms(self):
        np.testing.assert_allclose(np.mean(self.s.tones**2,axis=1),.115**2,rtol=1e-12)

    def test_frozen_gain(self):
        from world import background,rng
        start=background(rng(2026,0,0),15*HOP)
        for amp in (1.,30.):
            g=front.waveform_gain(np.r_[start,amp*render(self.s,0)],calibration_frames=15)
            self.assertEqual(g.scale,self.gain)

    def test_history_and_flux(self):
        x=self.a
        t=self.s.onset+CUE
        self.assertGreater(np.abs(x[0,t:t+2]-x[1,t:t+2]).max(),0)
        np.testing.assert_array_equal(x[0,t+2:],x[1,t+2:])
        np.testing.assert_array_equal(x[0,:self.s.onset],x[1,:self.s.onset])

    def test_causal_stream(self):
        f=front.CausalFrontend(self.gain)
        x=np.concatenate([self.history, render(self.s,0), render(self.s,1)])
        live=np.stack([f.step(y) for y in x.reshape(-1,HOP)])
        offline=np.vstack([self.a[0], hear(render(self.s,1),self.gain,render(self.s,0)[-2*HOP:])])
        np.testing.assert_allclose(offline,live[2:],atol=1e-6,rtol=1e-6)

    def test_mutate_future(self):
        wave=render(self.s,0)
        n=self.s.onset+15
        wave[n*HOP:]=20
        np.testing.assert_array_equal(hear(wave,self.gain,self.history)[:n],self.a[0,:n])

    def test_no_release_prelude(self):
        from world import background,rng
        for i in range(12):
            s=scene(42,2,i)
            g=rng(42,2,5,i)
            bg=background(g,FRAMES*HOP)*g.uniform(.80,1.18)
            np.testing.assert_array_equal(bg[:s.release],s.noise[:s.release])

    def test_rng_isolation(self):
        x=scene(2026,0,0)
        scene(2026,25,100)
        y=scene(2026,0,0,held=True)
        np.testing.assert_array_equal(x.noise,y.noise)
        self.assertEqual((x.release,x.identities),(y.release,y.identities))
        self.assertFalse(np.array_equal(x.tones,y.tones))

    def test_memory_clear(self):
        d=DelayedReader()
        for row in self.a[1,:self.s.onset+CUE]:
            d.observe(row)
        self.assertEqual(d.choose(),(1,1))
        d.clear()
        self.assertFalse(d.h.any() or d.delta.any() or d.count)
        self.assertEqual(d.choose(),(0,0))

    def test_listener_independent(self):
        p=Listener('full')
        for row in self.a[1,:self.s.onset+CUE]:
            p.step(row)
        self.assertEqual(p.memory,1)
        p.clear()
        self.assertEqual(p.memory,-1)

    def test_reflex_never_catches(self):
        for i in range(10):
            s=scene(9,0,i)
            if s.release is not None:
                a=Collector()
                round_step(a,Listener('reflex'),hear(render(s,0),self.gain,self.history),s.release,0)
                self.assertEqual((a.opens,a.hits),(1,0))

    def test_one_bit_ignores_early_late(self):
        def actions(x):
            agent=Listener('one_bit')
            return [agent.step(obs) for obs in x]
        self.assertEqual(actions(self.a[0]),actions(self.a[1]))
        self.assertNotEqual(actions(self.a[0]),actions(self.a[2]))


class AuditTests(unittest.TestCase):
    def test_true_reset_and_residual(self):
        from audit import diagnostic
        gain,h=calibration(7,0)
        s=scene(7,0,0)
        views=alternatives(s,gain,h)
        out,n=diagnostic(s,views,gain)
        self.assertEqual(n,41)
        np.testing.assert_array_equal(out[:,0,0],np.arange(3))
        np.testing.assert_array_equal(out[:,1,0],np.arange(3))
        np.testing.assert_array_equal(out[:,2:],0)

    def test_injected_background_leak_fails(self):
        from audit import diagnostic
        gain,h=calibration(7,0)
        s=scene(7,0,0)
        views=alternatives(s,gain,h)
        views[2,s.onset+CUE+24,32]+=.001
        with self.assertRaisesRegex(ValueError,'background leak'):
            diagnostic(s,views,gain)

    def test_exam_sampling(self):
        seen=set()
        for i in range(40):
            s=scene(90,3,i)
            self.assertEqual(s.outcome,s.identities[0])
            self.assertEqual(s.outcome==2,s.identities[1]==2)
            seen.add((s.outcome,s.identities[2]))
        self.assertEqual(len(seen),9)

    def test_all_golden_strategies(self):
        from audit import symbolic
        self.assertEqual(symbolic()['verified_groups'],24)

    def test_full_action_is_off_grid(self):
        gain,h=calibration(700,0)
        observed=set()
        for i in range(25):
            s=scene(700,0,i,held=False)
            a=Collector()
            events=[]
            round_step(a,Listener('full'),hear(render(s,s.outcome),gain,h),s.release,0,events)
            self.assertEqual((a.opens,a.hits),(int(s.outcome!=2),)*2)
            if s.release:
                observed.add(s.outcome)
                self.assertEqual(events[-1][0],s.release)
                self.assertEqual(events[0][0]%HOP,0)
        self.assertEqual(observed,{0,1})


if __name__=='__main__':
    unittest.main()
