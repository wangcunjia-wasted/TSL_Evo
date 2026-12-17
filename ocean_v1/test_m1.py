import tempfile, unittest
from m1_probe import ROOT, Stage6M2Chain, encode, run_direct_blend_rollout, driver, FIRST_OUTPUT, HORIZON
import numpy as np
from m1_body import Life, Ear, save, restore, gain, RATE, INITIAL, UNIFORM


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chain=Stage6M2Chain()
        cls.raw=np.load(ROOT/'pilot_m1a/wild_10503.npy',allow_pickle=False)
        cls.d=driver('wild',10501,125)

    def test_reference(self):
        enc=encode(self.chain,self.raw)
        self.assertLess(enc.key_diff,1e-5)
        for mode in ('A','online'):
            r=run_direct_blend_rollout(self.chain,enc,blend_mode=mode)
            ear=Ear(mode)
            predictions=[]
            choices=[]
            for t,p in enumerate(self.raw):
                issued=ear.step(self.chain,p)
                if t<FIRST_OUTPUT:
                    self.assertIsNone(issued)
                else:
                    predictions.append(issued)
                    choices.append(ear.choice)
            self.assertTrue(ear.calls>0)
            self.assertEqual(choices[:-HORIZON],r['ch_life'])
            mse=np.mean((np.array(predictions[:-HORIZON])-enc.targets[FIRST_OUTPUT+HORIZON:])**2,axis=1)
            np.testing.assert_allclose(mse,r['mse_out_f'],rtol=0,atol=1e-12)

    def test_restart(self):
        for mode in ('A','online'):
            a=Life(mode,self.d.digest)
            for _ in range(74):a.step(self.chain,self.d)
            with tempfile.TemporaryDirectory(dir=ROOT) as td:
                from pathlib import Path
                f=Path(td)/'run.chk'
                save(f,a)
                b=restore(f,self.d)
                with self.assertRaises(ValueError):restore(f,driver('wild',10502,125))
                for _ in range(51):
                    for obj in (a,b):obj.step(self.chain,self.d)
                    np.testing.assert_array_equal(a.world.z,b.world.z)
                    np.testing.assert_array_equal(a.q,b.q)
                self.assertEqual(a.report(),b.report())

    def test_delay(self):
        a=Ear('A')
        for t,p in enumerate(self.raw[:FIRST_OUTPUT+HORIZON+1]):
            a.step(self.chain,p)
            self.assertEqual(len(a.errors),int(t>=FIRST_OUTPUT+HORIZON))

    def test_inertia_and_clock(self):
        self.assertAlmostEqual((1-RATE)**5,np.exp(-1))
        a=Life('hold',self.d.digest)
        b=Life('passive',self.d.digest)
        for t in range(FIRST_OUTPUT+1):
            a.step(self.chain,self.d)
            b.step(self.chain,self.d)
        self.assertEqual(a.removed,b.removed)
        self.assertAlmostEqual(a.q.sum(),1.)
        self.assertFalse(np.array_equal(a.q,b.q))
        self.assertTrue((gain(a.q)>0).all())
        self.assertLess(a.err,1e-8)

    def test_empty_world(self):
        from ocean import make_drive
        d=make_drive(1,125,125,np.zeros((125,6,32)))
        life=Life('passive',d.digest)
        for _ in range(125):life.step(self.chain,d)
        self.assertAlmostEqual(life.reserve,INITIAL-1.25)
        self.assertEqual(life.removed+life.radiated+life.world.energy,0.)

if __name__=='__main__':unittest.main()

