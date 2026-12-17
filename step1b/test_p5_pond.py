import unittest
import numpy as np
import p5_pond as p


def empty(n=8,l=2,r=100):
    return p.Plays(*(np.zeros((n,l,r),np.int8) for _ in range(3)))


class Rules(unittest.TestCase):
    def test_exact(self):
        rates=p.shares()
        for i in range(9):
            self.assertEqual(i*rates[i],min(10*i,36)*840)
        self.assertEqual(rates[0],0)
        self.assertEqual(p.shares(80).tolist(),[0]+[8400]*8)

    def test_same_frame_and_carry(self):
        f=np.zeros((2,1,320),bool)
        f[0,0,[49,59,159,160]]=True
        f[1,0,[48,59,159,174]]=True
        r=np.array([[60*640,-1]])
        a=p.actions(f,r)
        self.assertEqual(a.hit[:,0,0].tolist(),[1,1])
        self.assertEqual(a.after[:,0,1].tolist(),[0,1])
        # New command at the instant of release cannot catch the current food.
        f.fill(False)
        f[0,0,59]=True
        a=p.actions(f,r)
        self.assertEqual((a.hit.sum(),a.before.sum(),a.after.sum()),(0,0,1))

    def test_exit(self):
        a=empty(r=2)
        a.hit[:]=1
        a.before[:]=1
        a.before[0,:,0]=10
        death,cash,h,paid=p.live(a)
        self.assertTrue((death[0]==1).all())
        self.assertEqual(h[0].sum(),0)
        self.assertTrue((paid[1:]==36*840//7).all())
        self.assertEqual(cash[0,0],-840)
        a=empty(r=2)
        a.after[0,0,0]=9
        a.hit[0,0,1]=1
        self.assertEqual(p.live(a)[0][0,0],2)
        self.assertEqual(p.live(a)[2].sum(),0)

    def test_shuffle_and_symmetry(self):
        rng=np.random.default_rng(7)
        a=empty()
        a.before[:]=rng.integers(0,2,a.hit.shape)
        a.hit[:]=a.before
        a.after[:]=rng.integers(0,2,a.hit.shape)
        perm=rng.permutation(8)
        for x,y in zip(p.live(a),p.live(a.take(perm))):
            np.testing.assert_equal(x[perm],y)
        labels=rng.integers(0,2,(2,100))
        x,y=p.summary(a,labels),p.summary(a,1-labels)
        self.assertEqual(x['early'],y['late'])
        self.assertEqual(x['alive'],y['alive'])
        self.assertEqual(x['ghost_seats'],y['ghost_seats'])

    def test_own_parent_excluded(self):
        a=empty(56,r=1)
        a.hit[:3]=1
        a.before[:3]=1
        a.hit[8]=a.before[8]=1
        idx,pay,final,change=p.select('C2',a,np.arange(8),np.arange(56))
        # Parent 0 and clone 8 face the exact same other two catchers.
        np.testing.assert_equal(pay[0],pay[8])
        np.testing.assert_equal(idx,np.arange(8))
        self.assertEqual(change.sum(),0)

    def test_sequential_update(self):
        a=empty(56,r=1)
        a.hit[8::6]=1
        a.before[8::6]=1
        order=np.arange(8)
        idx,v,final,change=p.select('C2',a,order,np.arange(56))
        self.assertEqual(v[8,0],7*840)
        self.assertEqual(v[50,0],1.5*840)
        self.assertTrue((final==1.5*840).all())
        self.assertTrue((change>0).all())
        np.testing.assert_equal(idx,8+6*order)
        # Independent rerun: C1 encounters the original seven, C0 pays in full.
        for arm,r in [('C0',7),('C1',1.5)]:
            idx2,v,fin,_=p.select(arm,a,order,np.arange(56),a.take(idx[1:]))
            self.assertTrue((fin==r*840).all())
            np.testing.assert_equal(idx2,idx)

    def test_all_ties(self):
        a=empty(56)
        for arm in p.ARMS:
            idx,_,fin,c=p.select(arm,a,np.arange(8)[::-1],np.arange(56)[::-1],empty(7))
            np.testing.assert_equal(idx,np.arange(8))
            self.assertEqual(c.sum(),0)
            self.assertTrue((fin==-84000).all())

    def test_replay(self):
        rng=np.random.default_rng(66)
        f=rng.random((8,3,16000))<.006
        release=rng.integers(30000,60000,(3,100))
        release[0,::3]=-1
        a=p.actions(f,release)
        for i,l in np.ndindex((8,3)):
            last=-9600
            for j,r in enumerate(release[l]):
                caught=0
                count=0
                for n in np.flatnonzero(f[i,l,160*j:160*j+160]):
                    t=640*(160*j+int(n)+1)
                    if t>=last+9600:
                        last=t
                        count+=1
                        caught+=int(3840<=r-640*(n+1)<=8640)
                self.assertEqual(caught,a.hit[i,l,j])
                self.assertEqual(count,a.before[i,l,j]+a.after[i,l,j])

    def test_potential(self):
        rng=np.random.default_rng(67)
        a=empty(56)
        a.hit[:]=rng.integers(0,2,a.hit.shape)
        a.before[:]=a.hit
        a.after[:]=rng.integers(0,2,a.hit.shape)
        idx,v,final,change=p.select('C2',a,rng.permutation(8),rng.permutation(56))
        self.assertEqual(p.potential(a.take(idx))-p.potential(a.take(np.arange(8))),change.sum())
        self.assertTrue((change>=0).all())
        np.testing.assert_equal(p.partition(a,idx,80),p.payoff(a.take(idx),np.zeros((2,100),int)))


if __name__=='__main__':
    unittest.main()

