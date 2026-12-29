from pathlib import Path
import sys,time
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'code'))
from lab import *
def build():
    start=time.monotonic()
    data={}
    for t in DEV+TEST:
        for n in range(6101,6107):
            x,p,q=inputs(n)
            m=features(measure(t,np.vstack([x,p]),4800))
            for k,v in dict(m,y=truth(t,q)).items():data[f'{t}_{n}_{k}']=v
    with (here/'archive.npz').open('xb') as f:np.savez_compressed(f,**data)
    write(here/'archive.json',dict(sha256=sha(here/'archive.npz'),seconds=time.monotonic()-start))
if __name__=='__main__':build()
