import unittest
import numpy as np
from p7b_exams import (seed,exam_life,gap_life,cuts,behavior,passed,resident,
                      candidates,checks,label_trial)
from p3_core import render_life
from pilot4 import BANDS

class Exams(unittest.TestCase):
    def test_coast(self):
        key=seed(0,10,3,0)
        x,alt,ev=exam_life(key,1,12,'Coast')
        for i in range(3):
            a,y=render_life(key,1,BANDS[3],i,12)
            np.testing.assert_array_equal(a,x[i])
            np.testing.assert_array_equal(y,ev[:,:3])
        self.assertEqual(len(alt),int((ev[:,0]<2).sum()))

    def test_gap(self):
        key=seed(0,13,3,256)
        for gap in (False,True):
            a,y=gap_life(key,0,'Coast',gap,8)
            b,z=cuts.gap_life(key,0,gap,rounds=8)
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(y,z)
        a,y=gap_life(key,1,'West',True,12)
        b,z=gap_life(key,1,'West',False,12)
        np.testing.assert_array_equal(y[:,1:],z[:,1:])
        self.assertEqual(a.shape,b.shape)
        self.assertEqual(sorted(y[:,0]),[140]*6+[180]*6)

    def test_blind_food(self):
        m=dict(net=.8,survival=7,late=.90,early=.01,opens=30,false_open=.05,gain=[800000]*8)
        z=dict(clued=m,swap=m,indep=dict(m,gain=[0]*8))
        checks(z,100)
        self.assertTrue(behavior(z,'late') and z['qualified'])
        self.assertEqual(label_trial(z,np.zeros((8,100),int))[0],'mixed')
        z['swap']=dict(m,gain=[400000]*8,late=.85)
        self.assertEqual(label_trial(z,np.zeros((8,100),int))[0],'mixed')
        z['swap']['late']=.45
        self.assertEqual(label_trial(z,np.zeros((8,100),int))[0],'late')
        z['swap']['gain']=[400000]*6+[810000]*2
        self.assertEqual(label_trial(z,np.zeros((8,100),int))[0],'mixed')

    def test_eligibility(self):
        m=dict(line=dict(arrival='x',local_birth=240))
        self.assertFalse(resident(m,240))
        m['line']['local_birth']=241
        self.assertTrue(resident(m,240))
        m['line']['arrival']=None
        self.assertFalse(resident(m,240))
        gap=dict(net=.04,survival=5,late=.4,false_open=.15)
        d=dict(local=dict(gap=gap,sham=dict(changed_actions=0)),paired=dict(all=dict(max_score_gap=0,action_disagreements=0)))
        self.assertTrue(passed(d,'local','late'))
        gap['survival']=4
        self.assertFalse(passed(d,'local','late'))
        gap['survival']=6
        d['paired']['all']['max_score_gap']=.0001
        self.assertFalse(passed(d,'local','late'))

if __name__=='__main__':unittest.main()
