"""Public design, simulator boundary and append-only evidence."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CELLS=('normal','clock','material','both')
DEV=('suspension','tire')
TEST=('impact','roof')
def ensure(ok,msg):
    if not ok:raise ValueError(msg)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def digest(data):return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()
def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(data,f,separators=(',',':'),allow_nan=False);f.write('\n')
def read(p):return json.loads(p.read_bytes())
def inputs(seed):
    rng=np.random.default_rng(seed)
    def lhs(n):
        x=np.column_stack([(rng.permutation(n)+rng.random(n))/n for j in range(3)])
        x[:,:2]=.8+.4*x[:,:2]
        return x
    start=lhs(24);pool=lhs(192)
    normal=rng.uniform([.8,.8,.03],[1.2,1.2,.97],(64,3))
    extra=normal.copy()
    for i in range(len(extra)):extra[i,i%2]=rng.uniform(*((.68,.78)if i%4<2 else(1.22,1.32)))
    return start,pool,np.concatenate([normal,extra])
def simulate(task,x,hz):
    if task=='roof':
        sys.path.insert(0,str(ROOT.parent/'2026-12-29-method/code'))
        import oracle
        sys.path.pop(0)
        return np.array([oracle.sample(a,b,9+18*c,hz) for a,b,c in x])
    from forward import response
    return response(task,x,hz)
def target(task,q):
    low,high=[simulate(task,q,h).reshape(2,64)for h in (4800,9600)]
    return np.array([low[0],high[0],low[1],high[1]])
def public(task,seed):
    ensure(task in DEV,'held-out task')
    x,p,q=inputs(seed)
    a=simulate(task,np.vstack([x,p]),4800)
    return dict(task=task,seed=seed,initial=a[:24].tolist(),pool=a[24:].tolist(),test=target(task,q).tolist())
