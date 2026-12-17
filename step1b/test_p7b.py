import unittest
import numpy as np
from p7b_world import *
import p7b_evolve as e

class Islands(unittest.TestCase):
    def test_render(self):
        key=seed(1,1,1,4)
        raw,y=paired_life(key,2,1,20)
        for i,a in enumerate(ARMS):
            gain,hist=w.calibration(key,2)
            for j in range(20):
                s=scene(key,2,j,a,1)
                wave=w.render(s,s.outcome)
                np.testing.assert_array_equal(w.hear(wave,gain,hist),raw[i,160*j:160*(j+1)])
                np.testing.assert_array_equal(y[i,j],(s.outcome,s.release or -1,s.onset))
                hist=wave[-2*w.HOP:]
        self.assertTrue((y[0,:,0]!=y[1,:,0]).any())
    def test_priors(self):
        for a in ARMS:
            t=np.array([labels(seed(2,1,0,15),i,j,a) for i in range(32) for j in range(100)])
            p=PRIOR[a]
            for k in (0,1,2):
                np.testing.assert_allclose(np.bincount(t[:,k])/len(t),p,atol=.035)
            np.testing.assert_array_equal(t[:,0]==2,t[:,1]==2)
            self.assertTrue((t[:,0]!=t[:,1]).any())
            self.assertGreater(len(set((t[:,0].reshape(32,100)==2).sum(1))),1)
    def test_seeds(self):
        keys=[seed(r,k,z,g,a) for r in range(3) for k in range(18) for z in range(4) for g in range(257) for a in range(3)]
        self.assertEqual(len(set(keys)),len(keys))
        self.assertGreater(min(keys),470001002)
    def test_fork(self):
        for i,a in enumerate(ARMS):
            lab=a+'_B3'
            self.assertEqual(list(e.plan_groups(i,3,241,240))[-1],(lab+'_stop',lab,False))
            self.assertEqual(list(e.plan_groups(i,3,244,240)),[(lab,lab,True),(lab+'_stop',lab+'_stop',False)])
            self.assertFalse(list(e.plan_groups(i,0,240,240))[0][-1])
    def test_inheritance(self):
        x=np.zeros((8,1089),np.float32)
        gen=np.arange(8)
        mother=e.finish('West_B2',0,x,None,{},gen)
        e.ancestors(mother,None,None)
        local=e.finish('West_B3',0,x,None,{},gen)
        e.ancestors(local,None,None)
        rng=e.schedule(1,3,4,0)
        donors=mother,gen[::-1]
        pool,inc=e.make_pool(local,rng,donors)
        chosen=gen.copy()
        for i in rng[3]:chosen[i]=8+6*i+1
        pop=e.finish('West_B3',4,pool,local,inc,chosen)
        e.ancestors(pop,local,donors)
        for i,p in zip(rng[3],[7,6]):
            self.assertEqual(pop.lineage[i]['founder'],f'West_B2/0/{p}')
        kids=e.finish('West_B3',5,pool,pop,{},8+gen*6)
        e.ancestors(kids,pop,None)
        self.assertEqual([m['founder'] for m in kids.lineage],[m['founder'] for m in pop.lineage])
    def test_independence(self):
        self.assertFalse(np.array_equal(e.schedule(0,0,3,0)[0],e.schedule(0,0,3,1)[0]))
        self.assertEqual(RES,(64,36,36,36))
if __name__=='__main__':unittest.main()
