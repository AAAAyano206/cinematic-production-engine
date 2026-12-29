"""Judge-side integration. Policies never receive a task name or a trace store."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'2026-12-29-discovery'
sys.path.insert(0,str(OLD/'code'))
from design import inputs,read,write,ensure,sha,digest
OUT=ROOT/'results'
DEV=('suspension','tire','impact')
TEST=('belt','pillar')
GROUPS=('duration','curve','impulse','energy','rebound','nodes')

def measure(task,x,hz):
    if task in DEV:
        from source import trace
    else:
        ensure(task in TEST,'unknown rig')
        from target import trace
    a=trace(task,x,hz)
    f,s,n=a['force'],a['travel'],a['nodes']
    ensure(n.shape==(len(x),f.shape[1]+1,len(a['node_names'])) and s.shape==f.shape,'alignment')
    ensure(np.allclose((f>0).sum(1)/hz,a['duration']) and
           np.allclose(f.sum(1)/hz,a['impulse']),'quadrature')
    ensure((f>=0).all() and np.isfinite(n).all() and (a['energy']>=-1e-9).all()
           and (a['rebound']>=0).all() and not np.any(a['rebound'][~a['released']]),'loads')
    return a

def features(a):
    f,s,z=a['force'],a['travel'],a['nodes']
    # Every time sample contributes. Normalize each node coordinate separately.
    z=z-z[:,:1]
    z=z/(np.max(abs(z),axis=1,keepdims=True)+1e-12)
    return dict(peak=a['peak'][:,None],duration=a['duration'][:,None],
        curve=np.column_stack([f.max(1), (f*s).sum(1)/(1+f.sum(1)),
                               (f[:,:-1]*np.diff(s,axis=1)).sum(1),
                               (f*np.linspace(0,1,f.shape[1])).sum(1)/(1+f.sum(1))]),
        impulse=a['impulse'][:,None],energy=a['energy'][:,None],
        rebound=np.column_stack([a['released'],a['rebound']]),
        nodes=np.column_stack([(z**2).mean((1,2)),z.mean((1,2)),
                               np.abs(np.diff(z,axis=1)).sum(1).mean(1),
                               (z[:,-1]**2).mean(1)]))

def truth(task,q):
    rows=[measure(task,q,h)['peak'].reshape(2,64) for h in (4800,9600)]
    return np.array(rows).transpose(1,0,2).reshape(4,64)

def stats(pred,y):
    p=pred.reshape(2,64).repeat(2,axis=0)
    e=abs(p-y)
    return np.stack([e.mean(1),np.quantile(e,.95,axis=1),e.max(1),(p<0).sum(1)],axis=-1)

def passed(a,b):
    return ((a[...,0]<=.98*b[...,0])&(a[...,0]<b[...,0])&
            (a[...,1:]<=b[...,1:]).all(-1))
