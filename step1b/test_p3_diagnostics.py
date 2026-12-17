import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from p3_diagnostics import dissect, representative
from pilot3 import Population, load, save, advance, train
from p3_core import *


class DiagnosticsTests(unittest.TestCase):
    def fixture(self, zone, commands, empty=False):
        # One trial with release at 2400ms, or an empty trial.
        f=np.zeros((1,160),bool)
        for dt in commands:
            f[0,(2400-dt)//40-1]=True
        s=Sound(None,np.array([[2 if empty else 0]]),np.array([[-1 if empty else 2400*16]]),
                np.array([[30]]),ZONES[zone])
        b=s.biome
        rows=accounts(f[None],s.outcomes,s.releases,16*b.warm_ms,16*b.end_ms,
                      round(b.cost*10000),160,640,9600)[0]
        return dissect(f,s,rows)['empty' if empty else 'early']

    def test_disjoint(self):
        t=self.fixture(1,[560,400,280])
        self.assertEqual((t['premature'],t['rejected']),(1,2))
        self.assertEqual(self.fixture(1,[400])['hit'],1)
        self.assertEqual(self.fixture(0,[640,40])['overwritten'],1)
        self.assertEqual(self.fixture(0,[640])['hit'],1)
        self.assertEqual(self.fixture(0,[640,0])['hit'],1)
        self.assertEqual(self.fixture(0,[])['no_request'],1)
        self.assertNotIn('premature',self.fixture(0,[640],True))
        self.assertEqual(self.fixture(0,[640],True)['false_open'],1)

    def test_lineage(self):
        p=Population(None,[dict(arrival='origin',local_birth=-1),
                           dict(arrival='origin',local_birth=32),
                           dict(arrival=None,local_birth=33)])
        self.assertIsNone(representative(p,32))
        p.lineage.append(dict(arrival='origin',local_birth=33))
        self.assertEqual(representative(p,32),3)

    def test_resume(self):
        h=tensor(np.random.default_rng(15).normal(size=(1,160,24)))
        s=Sound(h,np.array([[2]]),np.array([[-1]]),np.array([[30]]),ZONES[0])
        p=Population(initial(982,0,h)[2],[])
        pop,log,rows=advance(982,0,0,'on',p,None,s)
        with TemporaryDirectory(dir=HERE) as name:
            root=Path(name)
            save(root,0,{'key':pop},{'key':log},{'key':rows},1,0)
            restored,_=load(root,0)
            a=advance(982,0,1,'on',pop,None,s)
            b=advance(982,0,1,'on',restored['key'],None,s)
            np.testing.assert_array_equal(a[0].genes,b[0].genes)
            np.testing.assert_array_equal(a[2],b[2])
            self.assertEqual(a[0].lineage,b[0].lineage)
            with self.assertRaises(FileExistsError):
                save(root,0,{}, {}, {},0,0)

if __name__=='__main__':
    unittest.main()

