import unittest
import warnings
from pilot4 import *
from p4_gru import forward as gru


class PilotFour(unittest.TestCase):
    def setUp(self):
        self.h=torch.randn(2,321,24,device=DEVICE)
        self.head=birth(91,0,self.h)

    def test_birth(self):
        a=scores(self.head['elite'],self.h)
        self.assertTrue(torch.equal(a,scores(self.head['p2'],self.h)))
        self.assertTrue(torch.equal(a,scores(self.head['rank'],self.h)))

    def test_kernel(self):
        p=clip(self.head['elite']+mutations(91,0,1,1089)[:8])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fast=gru(p,self.h)
            ref=gru(p,self.h,True)
        for a,b in zip(fast,ref):
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        other=self.h.clone()
        other[0,200:]=0
        for a,b in zip(fast,gru(p,other)):
            self.assertTrue(torch.equal(a[:,1],b[:,1]))
            self.assertTrue(torch.equal(a[:,0,:200],b[:,0,:200]))

    def test_rank(self):
        dg=mutations(0,2,8,1089)
        x=np.ones(56)
        np.testing.assert_array_equal(rank_direction(x,dg,[]),np.zeros(1089))
        x[8]=500
        np.testing.assert_array_equal(rank_direction(x,dg,[0,4]),np.zeros(1089))
        self.assertGreater(rank_direction(x,dg,[])@dg[0],0)
        np.testing.assert_array_equal(rank_direction(x,dg,[]),rank_direction(5*x+3,dg,[]))

    def test_copy(self):
        for a,p in self.head.items():
            parents=Population(p,[])
            g,m,_,_=plan(91,0,0,a,'on',parents,None)
            source=Population(g,m)
            local=Population(g*.9,m)
            pop,meta,omit,_=plan(91,1,4,a,'on',local,source)
            other=plan(91,1,4,a,'off',local,None)[0]
            changed=np.flatnonzero((pop!=other).any(axis=1))
            self.assertEqual(len(changed),4)
            self.assertEqual(len(omit),2)
            for i,pair in enumerate(omit):
                np.testing.assert_array_equal(pop[8+pair*2],g[i])
                self.assertEqual(meta[8+pair*2]['local_birth'],-1)
                self.assertIsNotNone(meta[9+pair*2]['arrival'])

    def test_streams(self):
        k=[key(r,u,z,g) for r in range(2) for u in range(10) for z in range(4) for g in range(417)]
        self.assertEqual(len(set(k)),len(k))
        self.assertTrue(min(k)>18050000)
        self.assertEqual(BANDS[3],ZONES[1])
        self.assertEqual([b.cost for b in BANDS],[.35,.55,1.1,2.0])

    def test_boundaries(self):
        from p3_core import make_scene_biome
        for k in range(10):
            scenes=[make_scene_biome(19191111,0,k,b) for b in BANDS]
            self.assertEqual(len(set(s.release for s in scenes)),1)
            for s in scenes[1:]:
                np.testing.assert_array_equal(s.noise,scenes[0].noise)


if __name__=='__main__':
    unittest.main()
