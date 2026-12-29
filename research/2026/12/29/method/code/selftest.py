import unittest
from copy import deepcopy
from blind import *
from gate import judge

def synthetic(seed):
    groups={}
    for c,(j,hz) in zip(CELLS,[(0,4800),(0,9600),(1,4800),(1,9600)]):
        rows=[dict(hz=hz,truth=t[j][2],public=[*t[j][:2],120.,42.,75.]) for t in draws(seed,N)]
        arms={n:dict(proposal=[10.0]*N,measured=[75.+v]*N)
              for n,v in zip(ARMS,[2.,1.,.25,.6,.4,1.1,.5])}
        groups[c]=dict(rows=rows,arms=arms)
    return groups
class Test(unittest.TestCase):
    def setUp(self):self.g=synthetic(111)
    def test_good(self):
        r=paired([self.g,synthetic(112)])
        self.assertTrue(r['bounded_evidence'])
        self.assertFalse(r['phase_release'])
    def test_tail(self):
        self.g['clock']['arms']['m2']['measured'][0]=76.01
        self.assertIn(['clock','m2','worst'],judge(self.g)['failed'])
    def test_dropped(self):
        del self.g['both']['arms']['cut']
        with self.assertRaises(ValueError):judge(self.g)
    def test_duplicate(self):
        with self.assertRaises(ValueError):paired([self.g,self.g])
    def test_cross(self):
        self.g['clock']['rows'][1]['public'][0]+=.01
        with self.assertRaises(ValueError):judge(self.g)
    def test_strong_control(self):
        self.g['material']['arms']['fixed']['measured']=[75.2]*N
        self.assertIn(['material','fixed','control'],judge(self.g)['failed'])
    def test_refit(self):
        tr=read(root/'edges.json')['rows'];tasks=read(root/'dev.json')['rows']
        res=fit_models(tr,tasks[:48],lambda a,b,z,h:80.,root/'work-7')
        for n in ARMS:
            y=infer(n,res['models'][n],[t['public'] for t in tasks])
            self.assertTrue(np.isfinite(y).all())
if __name__=='__main__':unittest.main()
