"""Protocol tests. No training, sound generation, model loading or sealed data."""
import unittest
import numpy as np
from pilot5 import label_trial, proposals, stream_id, competition_swap, real_per_seat
from p5_pond import Plays


def trial(early=.8,late=.45,swap_late=.18,wins=7,live=5,fp=.15):
    # Seven paired gains of .4 and one tie.
    normal=dict(net=.4,early=early,late=late,opens=30,survival=live,
                false_open=fp,gain=[400000]*8)
    swap=dict(early=.2,late=swap_late,gain=[0]*wins+[400000]*(8-wins))
    outcomes=np.tile(np.repeat([0,1,2],[25,25,50]),(8,1))
    return label_trial(dict(clued=normal,swap=swap),outcomes)


class Protocol(unittest.TestCase):
    def test_mixed_vs_dual(self):
        role,metric=trial()
        self.assertEqual(role,'mixed')
        self.assertTrue(metric['late_capable'])
        self.assertEqual(trial(late=.5)[0],'dual')
        self.assertEqual(metric['ideal_single_mean'],1.)
        self.assertAlmostEqual(metric['above_ideal'],-.6)

    def test_specialist(self):
        self.assertEqual(trial(early=.149,late=.40)[0],'late')
        self.assertEqual(trial(early=.15)[0],'mixed')
        self.assertEqual(trial(late=.05)[0],'early')

    def test_blind_late(self):
        for args in [dict(swap_late=.4),dict(live=4),dict(wins=6),dict(fp=.151)]:
            self.assertFalse(trial(**args)[1]['late_capable'])

    def test_rng(self):
        keys=[stream_id(r,j,g) for r in range(3) for j in range(8) for g in range(241)]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertNotIn(610199,keys)
        d,o,k=proposals(1,10)
        np.testing.assert_array_equal(d[::2],-d[1::2])
        np.testing.assert_array_equal(d,proposals(1,10)[0])
        self.assertEqual(sorted(o),list(range(8)))
        self.assertEqual(sorted(k),list(range(56)))

    def test_inversion(self):
        y=np.tile(np.arange(100)%4,(8,1))
        h=np.stack([y==0,y==1]*4).astype(np.int8)
        p=Plays(h,h,np.zeros_like(h))
        x=competition_swap(['early','late']*4,p,y)
        self.assertGreater(x[1]['late'],x[1]['early'])
        self.assertLess(x[7]['late'],x[7]['early'])
        self.assertEqual(x[4]['late'],x[4]['early'])
        self.assertIsNone(competition_swap(['early']*8,p,y))

    def test_fixed_opponents(self):
        h=np.zeros((8,1,100),np.int8)
        h[:,:,::4]=1
        p=Plays(h,h,np.zeros_like(h))
        competitors=p.take(np.arange(7))
        self.assertTrue((real_per_seat('C0',p,competitors)==-1).all())
        self.assertTrue((real_per_seat('C1',p,competitors)>=0).all())
        self.assertTrue((real_per_seat('C2',p,competitors)>=0).all())
        alone=h.copy()
        alone[1:]=0
        q=Plays(alone,alone,np.zeros_like(alone))
        self.assertGreaterEqual(real_per_seat('C1',q,competitors)[0,0],0)
        self.assertEqual(real_per_seat('C2',q,competitors)[0,0],-1)


if __name__=='__main__':
    unittest.main()
