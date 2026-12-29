"""Blocked sampling. Material and clock are crossed, never conflated."""
import json,time
from pathlib import Path
import numpy as np
import oracle
root=Path(__file__).resolve().parents[1]

def put(f,obj):
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x') as out:json.dump(obj,out,allow_nan=False,separators=(',',':'));out.write('\n')
    return json.loads(f.read_bytes())

def draws(seed,n):
    rng=np.random.default_rng(seed)
    for i in range(n):
        a,b=rng.uniform(.8,1.2,2);x=rng.uniform(9,27)
        e=rng.uniform(*((.68,.78) if i%4<2 else (1.22,1.32)))
        yield (a,b,x),(a,e,x) if i%2 else (e,b,x)

def measure(params,hz):
    a,b,x=params
    return dict(public=[a,b,*[oracle.sample(a,b,u,hz) for u in (8,28,x)]],truth=x,hz=hz)

def training(seed,n):
    return [measure(t,4800) for t,_ in draws(seed,n)]

if __name__=='__main__':
    start=time.monotonic()
    deps=oracle.dependencies()
    rows=training(5012039,480)
    if deps!=oracle.dependencies():raise RuntimeError('dependency change')
    put(root/'dev.json',dict(rows=rows,deps=deps,seconds=time.monotonic()-start))
    print('dev ready',len(rows),time.monotonic()-start)
