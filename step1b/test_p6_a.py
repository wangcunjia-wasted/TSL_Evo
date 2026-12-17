import unittest
from types import SimpleNamespace
import numpy as np
from p6_physics import (proposals, mutants, merge, trace, replay, net, Trace, UNIT, COSTS,
                        screen, confirmed, ARMS, SCALES)
from p6_crowding import audit_pool, BANDS


class TestMutations(unittest.TestCase):
    def test_proposals(self):
        d=proposals(1)
        np.testing.assert_array_equal(d[:,::2],-d[:,1::2])
        np.testing.assert_array_equal(d,proposals(1))
        self.assertFalse(np.array_equal(d,proposals(2)))
        np.testing.assert_array_equal(np.unique(SCALES,return_counts=True)[1],[32]*3)

    def test_module_freeze(self):
        g=np.zeros((8,1089),np.float32)
        d=proposals(1)
        x=[mutants(g,d,k,np.zeros(96,int),np.arange(96)) for k in ARMS]
        self.assertEqual([int((y[0]!=0).sum()) for y in x],[1089,1089,600,216,273,1089])
        np.testing.assert_array_equal(x[0],sum(x[2:5]))
        np.testing.assert_array_equal(x[0],x[5])
        np.testing.assert_array_equal(x[0]*.5,x[1])
        self.assertTrue((g==0).all())

    def test_birth(self):
        a=np.random.default_rng(42).normal(size=10000).astype(np.float32)
        np.testing.assert_array_equal(merge(a,a.copy()).view('u4'),a.view('u4'))
        np.testing.assert_array_equal(merge(a,-a),0)

    def test_screen(self):
        self.assertTrue(screen(5,100))
        self.assertFalse(screen(4,1))
        self.assertFalse(screen(6,101))

    def test_confirmation(self):
        self.assertTrue(confirmed(1,1,1,20,10,100))
        for args in [(0,1,1,20,10,100),(1,0,1,20,10,100),(1,1,1,19,10,100),(1,1,0,50,10,100)]:
            self.assertFalse(confirmed(*args))


class TestPool(unittest.TestCase):
    def test_all_windows(self):
        for b in BANDS:
            rel=640*50+16*np.array([[b.warm_ms,b.end_ms,b.warm_ms-1,b.end_ms+1,0]])
            s=SimpleNamespace(releases=rel,outcomes=np.zeros_like(rel))
            req=np.zeros((8,1,800),bool)
            req[:,:,49::160]=1
            t=trace(req,s,b)
            self.assertEqual(t.hit[0,0].tolist(),[1,1,0,0,0])
            self.assertEqual(t.post[0,0,4],1)
            audit_pool(req,s,b)

    def test_random_against_original(self):
        rng=np.random.default_rng(1)
        y=rng.integers(0,3,(3,100))
        rel=np.where(y<2,rng.integers(32000,50000,y.shape),-1)
        s=SimpleNamespace(releases=rel,outcomes=y)
        req=rng.random((8,3,16000))<.014
        for b in BANDS:
            p,_=audit_pool(req,s,b)
            self.assertLessEqual(p['36']['net'],p['80']['net'])

    def test_unchanged_opponents(self):
        rng=np.random.default_rng(2)
        hit=rng.integers(0,2,(9,4,100),dtype=np.int8)
        t=Trace(np.empty((9,0)),hit,hit.copy(),np.zeros_like(hit))
        p=t.take(np.arange(8))
        seats=np.arange(8)
        children=t.take(np.full(8,8))
        deaths=replay(p,COSTS,36,children,seats)
        for i in seats:
            idx=seats.copy()
            idx[i]=8
            np.testing.assert_array_equal(deaths[:,i],replay(t.take(idx),COSTS)[:,0])
        np.testing.assert_array_equal(replay(p,COSTS,36,p,seats),
                                      replay(p,COSTS).repeat(8,axis=1))

    def test_m3(self):
        hit=np.ones((8,1,100),np.int8)
        p=Trace(np.empty(8),hit,hit,hit*0)
        rivals=p.hit.sum(0)-p.hit
        for c in COSTS:
            np.testing.assert_array_equal(net(p,rivals,c),round((4.5-1-c)*UNIT*100))

    def test_death_exits(self):
        hit=np.zeros((8,1,100),np.int8)
        hit[:,:,19::4]=1
        t=Trace(np.empty(8),hit,hit*0,hit*0)
        np.testing.assert_array_equal(replay(t,COSTS),20)


if __name__=='__main__':
    unittest.main()
