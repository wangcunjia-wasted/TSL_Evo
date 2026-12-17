import unittest
import numpy as np
import p6b_evolve as e
from p6_physics import Trace,UNIT

class Protocol(unittest.TestCase):
    def test_times(self):
        raw=np.random.default_rng(127).normal(size=(8,1089)).astype('f')
        x,t=e.chrono(raw,e.noise(0,2,1,0))
        np.testing.assert_allclose(1/(1+np.exp(-x[:,e.Z1]-x[:,e.Z2])),np.exp(-.04/t),rtol=1e-6)
        np.testing.assert_array_equal(x[:,e.Z1],x[:,e.Z2])
        for row in t:
            np.testing.assert_array_equal(np.sort(np.floor(8*np.log(row/.06)/np.log(4/.06))),np.arange(8))
        mask=np.ones(1089,bool)
        mask[e.Z1]=mask[e.Z2]=False
        np.testing.assert_array_equal(raw[:,mask],x[:,mask])

    def test_streams(self):
        ids=[e.seed(r,k,z,g) for r in range(3) for k in range(20) for z in range(4) for g in range(257)]
        self.assertEqual(len(set(ids)),len(ids))
        self.assertGreater(min(ids),410000000)

    def test_birth(self):
        h=e.torch.randn(2,160,24,device=e.torch.device('cuda' if e.torch.cuda.is_available() else 'cpu'))
        x,y,_=e.start(1,2,h)
        np.testing.assert_array_equal(e.scores(x,h).cpu().numpy(),e.scores(y,h).cpu().numpy())
        self.assertFalse(np.array_equal(x,y))

    def test_antithetic(self):
        p=e.Population(np.zeros((8,1089),dtype='f'),[])
        x,d=e.make_pool(p,e.schedule(0,1,4))
        np.testing.assert_array_equal(x[8::2],-x[9::2])
        self.assertFalse(d)

    def test_migration(self):
        src=e.Population(np.repeat(np.arange(8)[:,None]*.1,1089,axis=1),[{'id':str(i)} for i in range(8)])
        p=e.Population(np.zeros_like(src.genes),[dict(id='u',arrival='early')]*8)
        plan=e.schedule(1,3,8)
        x,d=e.make_pool(p,plan,(src,[6,3,0,1,2,4,7,5]))
        self.assertEqual(len(d),4)
        sel=np.arange(8)
        for i,j in zip(plan[3],[6,3]):
            k=8+6*i
            sel[i]=k
            np.testing.assert_array_equal(x[k],src.genes[j])
            self.assertEqual(d[k],str(j))
            self.assertEqual(d[k+1],str(j))
        q=e.finish('A3',8,x,p,d,sel)
        self.assertEqual(q.lineage[plan[3][0]]['parent'],'6')
        self.assertEqual(q.lineage[plan[3][0]]['local_birth'],-1)
        i=plan[3][0]
        sel=np.arange(8)
        sel[i]=8+6*i
        kid=e.finish('A3_stop',241,x,q,{},sel)
        self.assertEqual(kid.lineage[i]['local_birth'],241)
        self.assertEqual(kid.lineage[i]['arrival'],q.lineage[i]['id'])

    def test_energy_only(self):
        for amt in [36,64,80]:
            hit=np.ones((56,4,10),np.int8)
            t=Trace(np.empty((56,1)),hit,hit,hit*0)
            idx,q,adv,final,rank=e.sweep(t,2.,amt,e.schedule(2,3,1))
            np.testing.assert_array_equal(idx,np.arange(8))
            np.testing.assert_array_equal(final,(amt/8-3)*UNIT*10)
            np.testing.assert_array_equal(adv,0)

    def test_sweep(self):
        rng=np.random.default_rng(11)
        h=rng.integers(0,2,(56,4,32),dtype=np.int8)
        t=Trace(np.empty((56,1)),h,h,h*0)
        plan=e.schedule(2,3,10)
        idx,q,adv,final,rank=e.sweep(t,2.,36,plan)
        order=plan[1]
        curr=np.arange(8)
        for i in order:
            oth=np.delete(curr,i)
            for j in [i]+list(range(8+6*i,14+6*i)):
                payoff=h[j]*np.minimum(10*UNIT,36*UNIT//(1+h[oth].sum(0)))-UNIT-2*UNIT*h[j].astype(np.int64)
                np.testing.assert_array_equal(q[j],payoff.sum(1))
            curr[i]=idx[i]
        self.assertTrue(np.all(np.diff(final.sum(1)[rank])<=0))


if __name__=='__main__':
    unittest.main()
