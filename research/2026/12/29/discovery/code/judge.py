"""Independent of predictor, grammar, selector and simulator."""
import numpy as np
from intervals import paired
from design import ensure,TEST,CELLS
CHAIN=('m0','m1','m2','m3')
CONTROL=('fixed','classic','cut','restart','frozen','fixed-topic','no-memory','direct','old','erased','passive','classic-design','classic-fit','parent-design','parent-fit')
ARMS=CHAIN+CONTROL
def score(packets,truth,interval=True):
    ensure(len(packets)==len(truth)==4,'bad count')
    decisions=[];loss=[];intervals={}
    for i,(p,y)in enumerate(zip(packets,truth,strict=True)):
        ensure(p['task']==TEST[i%2] and p['batch']==1+i//2,'order')
        ensure(set(p['arms'])==set(ARMS),'arms')
        target=np.array(y);ensure(target.shape==(4,64) and np.isfinite(target).all() and (target>=0).all(),'bad response')
        cell={};errors={};negative={}
        for k in ARMS:
            record=p['arms'][k]
            idx=record['indices']
            ensure(len(set(idx))==len(idx)==len(record['bought'])==24 and all(type(j)==int and 0<=j<192 for j in idx),'bad budget')
            z=np.array(record['pred'])
            ensure(z.shape==(128,) and np.isfinite(z).all(),'bad predictions')
            z=np.repeat(z.reshape(2,64),2,axis=0)
            negative[k]=(z<0).sum(axis=1)
            errors[k]=abs(z-target)
        loss.append(errors)
        for j,c in enumerate(CELLS):
            stats={k:dict(mean=float(e[j].mean()),p95=float(np.quantile(e[j],.95)),worst=float(e[j].max()),negative=int(negative[k][j])) for k,e in errors.items()}
            def compare(k,b):
                a=stats[k];r=stats[b]
                return [name for name in a if a[name]>(.98 if name=='mean' else 1)*r[name] or (name=='mean' and r[name]==0)]
            steps=[compare(k,b) for k,b in zip(CHAIN[1:],CHAIN[:-1])]
            controls=[k for k in CONTROL if 'mean' in compare('m3',k)]
            cell[c]=dict(stats=stats,steps=steps,controls=controls,passed=not any(steps) and not controls)
        decisions.append(cell)
    if interval:
        for k in CONTROL+('m2',):
            delta=np.array([e[k]-e['m3'] for e in loss]).reshape(2,2,4,64)
            intervals[k]=paired(delta,39047)
    total=sum(g[c]['passed'] for g in decisions for c in CELLS)
    return dict(decisions=decisions,passed_cells=total,intervals=intervals,
                eligible=bool(total==16 and interval and all(a>0 for t in intervals.values()for a,b in t)),production=False)
