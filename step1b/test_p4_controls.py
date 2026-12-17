import unittest
from p4_controls import *
from p3_core import accounts, Sound
from pilot4 import birth, evaluate, step, Population
from p4_gru import tensor


class TestControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base,_=frozen()
        cls.seed=key(91,7,3,8)
        cls.waves,cls.events=map(np.stack,zip(*(gap_life(cls.seed,l,False,rounds=6) for l in range(3))))
        cls.h=encode(cls.base,cls.waves)
        cls.g=birth(91,0,cls.h)['elite'][:1]
        cls.g[:,209:273]=np.random.default_rng(419).uniform(-.4,.4,(1,64))

    def test_gap(self):
        for l in range(3):
            x,e=gap_life(self.seed,l,True,rounds=6)
            np.testing.assert_array_equal(self.events[l,:,1:],e[:,1:])
            self.assertEqual(len(x),len(self.waves[l]))
            self.assertEqual(set(e[:,0]),{140,180})
            self.assertTrue(np.all(e[:,2]<e[:,0]*640))

    def test_physics(self):
        for rate in (.02,.1,.8):
            f=np.random.default_rng(407).random((3,len(self.waves[0])))<rate
            e=self.events
            ref=accounts(f[None],e[:,:,1].copy(),e[:,:,2].copy(),3840,8640,20000,160,640,9600)[0]
            actual=np.array([replay(a,b) for a,b in zip(f,e)])
            np.testing.assert_array_equal(ref,actual)

    def test_separate_memory(self):
        normal=predict(self.base,self.g,self.waves,self.events,'normal')
        sham=predict(self.base,self.g,self.waves,self.events,'sham')
        np.testing.assert_array_equal(normal,sham)
        changed=self.waves.copy()
        cut=self.events[0,0,3]
        changed[0,:cut]=0
        reset=predict(self.base,self.g,self.waves,self.events,'all')
        after=predict(self.base,self.g,changed,self.events,'all')
        np.testing.assert_array_equal(reset[0,cut:],after[0,cut:])
        self.assertGreater(np.max(abs(reset[0,:cut]-after[0,:cut])),1e-6)
        partial=predict(self.base,self.g,self.waves,self.events,'gated')
        np.testing.assert_allclose(partial[0,:cut],normal[0,:cut],atol=2e-6)
        self.assertGreater(np.max(abs(partial-normal)),1e-6)

    def test_rank_copy(self):
        e=self.events
        stream=Sound(self.h,e[:,:,1].copy(),e[:,:,2].copy(),e[:,:,3]-9,BANDS[3])
        p=Population(birth(91,3,self.h)['rank'],[])
        p,_,_=step(91,3,0,'rank','on',p,None,stream)
        a,_,r=step(91,3,1,'rank','on',p,None,stream)
        b,_,s=step(91,3,1,'rank','stop',p,None,stream)
        np.testing.assert_array_equal(r,s)
        np.testing.assert_array_equal(a.genes,b.genes)
        self.assertEqual(a.lineage[-1]['arrival'],b.lineage[-1]['arrival'])

if __name__=='__main__':
    unittest.main()
