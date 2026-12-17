"""Check that confirmation cannot accidentally pool seats, parents or prices."""
import unittest
import numpy as np
from pilot6_a import compare,candidates,flatten
from p6_audit import paired_rows


def pack(n,l):
    return dict(idx=np.arange(n),norm=np.ones(n),early=np.zeros((n,l),int),
                late=np.zeros((n,l),int),opens=np.zeros((n,l),int),
                lost_early=np.zeros((n,l),int),false_rounds=np.zeros((n,l),int),
                death=np.full((n,3,l),-1),pay=np.zeros((n,3,l),int))


class Confirmation(unittest.TestCase):
    def setUp(self):
        self.p=pack(8,4)
        self.x=pack(768,4)
        self.x['late'][[43,97],0]=5
        self.x['pay'][[43,97],:2]=5
        self.q=pack(8,8)
        self.n=pack(2,8)
        self.w=pack(2,8)
        self.w['idx']=self.n['idx']=np.array([43,97])
        self.n['pay'][:,1:]=1
        self.n['late'][:]=3
        self.y=np.tile(np.repeat([0,1,2],[25,25,50]),(8,1))

    def gate(self):
        return compare(self.x,self.p,self.y,self.n,self.w,self.q)

    def test_same_cost_and_identity(self):
        np.testing.assert_array_equal(self.gate(),[[0,1,0],[0,1,0]])
        self.w['idx']=np.array([97,43])
        with self.assertRaises(AssertionError):
            self.gate()

    def test_same_parent_and_late_control(self):
        self.q['late'][1]=3
        self.w['late'][0]=2
        self.assertFalse(self.gate().any())

    def test_export(self):
        data=dict(new_y=self.y,passed_M2=self.gate())
        for prefix,x in [('n_M2',self.n),('w_M2',self.w),('new_parent',self.q),('swap_parent',self.q)]:
            flatten(data,prefix,x)
        rows=paired_rows(data,
                         dict(rep=1,g=40,passes={'M2':[0,2,0]}),'M2',self.p,self.x,
                         candidates(self.x,self.p))
        self.assertEqual(len(rows),6)
        self.assertEqual([(x['seat'],x['variant']) for x in rows if x['confirmed']],[(1,44),(2,2)])


if __name__=='__main__':
    unittest.main()
