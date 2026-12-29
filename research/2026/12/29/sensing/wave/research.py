"""A disclosed developmental replay. Discover the observation equation, then learn in time."""
from pathlib import Path
import sys
work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent/'continuous'))
from run import *
from language import kernel,normalize
import policy as pol

def signals(a):
    for j,name in enumerate(a['node_names']):
        if name.endswith('_m'):
            yield name,a['nodes'][:,:,j]
    yield 'contact',a['travel']

def candidates(a):
    s=list(signals(a))
    for j,(n,z) in enumerate(s):
        yield n,z
        yield n+'-initial',z-z[:,:1]
        for k,(m,r) in enumerate(s):
            if j!=k and z.shape==r.shape:yield n+'-'+m,z-r

def choose(a):
    best=None
    for name,z in candidates(a):
        loss=abs(1000*z.max(1)-a['peak']).max()
        if best is None or loss<best[0]-1e-9:best=(float(loss),name,z*1000)
    return best

def lift(X,program):
    Z=X*np.array(program['axes'])
    for axis in program['links']:
        Z=np.column_stack([Z,X[:,axis]*X[:,2]*.18])
    return Z

def train(x,z,p):
    X=normalize(x)
    H=np.column_stack([np.ones(len(x)),X])
    Z=lift(X,p)
    K=kernel(Z,Z,p['family'])+H@H.T
    inv=np.linalg.inv(K+np.eye(len(x))*1e-7)
    w=inv@z
    loo=z-w/np.diag(inv)[:,None]
    errors=abs(loo.max(1)-z.max(1))
    score=errors.mean()+.14*errors.max()+.02*abs(loo-z).mean()
    return float(score),errors,w,inv

def predict(x,q,z,program):
    X,Q=map(normalize,[x,q])
    cross=kernel(lift(Q,program),lift(X,program),program['family'])+1+Q@X.T
    score,err,w,inv=train(x,z,program)
    return cross@w,cross@(inv@z.max(1))

def generation(seed,parents=None,hard=None):
    rng=np.random.default_rng(seed)
    for j in range(12):
        axes=np.exp(rng.uniform(-2.6,.15,3))
        family=str(rng.choice(['matern','rational','smooth']))
        links=[]
        if parents:
            p,r=parents
            axes[j%3]=p['axes'][j%3]
            axes[(j+1)%3]=r['axes'][(j+1)%3]
            family=p['family'] if j%2 else r['family']
            links=[hard]+(p['links'] if j%2 else r['links'])
        yield dict(axes=axes.tolist(),family=family,links=links)

def search(x,z,seed,parents=None,hard=None):
    scores=[]
    for p in generation(seed,parents,hard):
        loss,e,*_=train(x,z,p)
        scores.append(dict(loss=loss,formula=p,errors=e.tolist()))
    scores.sort(key=lambda a:a['loss'])
    return scores

def study(x,q,a):
    loss,signal,z=choose(a)
    y=a['peak']
    ensure(loss<1e-7,'unrecovered support observation')
    first=search(x,z,216)
    order=np.argsort(-abs(pol.standard(x).T@pol.standard(np.array(first[0]['errors']))))
    focus=int(order[0])
    parent=[v['formula']for v in first[:2]]
    later=search(x,z,217,parent,focus)
    cut=search(x,z,217)
    # Keep the insertion rule and ablate only the two parent axes and family.
    stripped=list(generation(217))
    for p in stripped:p['links']=[focus]
    stripped=min(stripped,key=lambda p:train(x,z,p)[0])
    out=dict(local=pol.estimate(None,x,y,None,q))
    for name,p in [('first',parent[0]),('second',later[0]['formula']),
                   ('frozen',cut[0]['formula']),('cut',stripped)]:
        series,direct=predict(x,q,z,p)
        out[name]=series.max(1)
        if name=='second':
            wave=series
            out['scalar']=direct
    return dict(error=loss,signal=signal,focus=focus,first=first,second=later,frozen=cut,
                cut=stripped),out,wave

def main():
    start=time.monotonic()
    original=read(base/'predictions.json')
    y=read(base/'truth.json')['y']
    records=[]
    for i,(t,s) in enumerate(cases(original['seeds'])):
        x,p,q=inputs(s)
        r=original['cases'][i]
        xx=np.vstack([x,p[r['points']]])
        a=simulate(t,xx,4800)
        # Only paid displacement channels and the original peak cross the estimator boundary.
        history,values,wave=study(xx,q,{k:a[k] for k in ('node_names','nodes','travel','force','peak')})
        actual=simulate(t,q,4800)
        target=next(v for n,v in candidates(actual) if n==history['signal'])*1000
        ensure(np.allclose(target.max(1),np.asarray(y[i])[[0,2]].ravel()),'readout')
        low=np.minimum(r['predictions']['shadow'],r['predictions']['augmented'])
        high=np.maximum(r['predictions']['shadow'],r['predictions']['augmented'])
        escaped=int(((values['second']<low-1e-8)|(values['second']>high+1e-8)).sum())
        scores={k:stats(v,y[i]).tolist()for k,v in values.items()}
        for k in ('fixed','classic','old-cut','old-blank','binary'):
            scores[k]=stats(np.asarray(r['predictions'][k]),y[i]).tolist()
        records.append(dict(task=t,program=history,metrics=scores,outside=escaped,
                           curve_mae=float(abs(wave-target).mean()),
                           predictions={k:v.tolist()for k,v in values.items()}))
        if i<7:
            with (work/f'{t}.npz').open('xb')as f:
                np.savez_compressed(f,x=q[:2],pred_mm=wave[:2],actual_mm=target[:2],hz=4800,
                                    signal=history['signal'])
    scores={k:np.asarray([r['metrics'][k] for r in records])for k in records[0]['metrics']}
    summary={}
    for k,v in scores.items():
        if k=='second':continue
        summary[k]=dict(strict=int(passed(scores['second'],v).sum()),
                        harm=int((scores['second'][...,0]>v[...,0]).sum()))
    one=passed(scores['first'],scores['local'])
    two=passed(scores['second'],scores['first'])
    write(work/'results.json',dict(records=records,summary=summary,first=int(one.sum()),
          second=int(two.sum()),both=int((one&two).sum()),seconds=time.monotonic()-start))
    print(summary,int(one.sum()),int(two.sum()))
if __name__=='__main__':main()
