"""New configurations of known systems. Commit the predicted curves by digest."""
from pathlib import Path
import sys,json,hashlib,time
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'wave'))
import integral as I
import research as R
import run as C
import numpy as np
from lab import read,write,ensure,sha,inputs

def manifest():
    ensure(C.manifest()==read(C.base/'seal.json'),'earlier dependency')
    return {str(p.relative_to(base.parent)):sha(p)for p in [C.base/'seal.json',
        R.work/'research.py',R.work/'integral.py',base/'plan.md',base/'commit.sha256',base/'test.py']}

def cases(seeds):
    ensure(len(set(seeds))==len(seeds)==2 and [hashlib.sha256(str(v).encode()).hexdigest() for v in seeds]
           ==(base/'commit.sha256').read_text().split(),'seed lock')
    for seed in seeds:yield from zip(C.rigs,np.random.SeedSequence(seed).spawn(7))

def run_model(x,q,a):
    # No task, seed, query observations, cache, or evaluator passed here.
    hist,forecasts,_=R.study(x,q,a)
    name,law,curves=I.solve(x,q,a,hist)
    y=a['peak']
    estimates=dict(anchor=forecasts['local'],scalar=forecasts['scalar'],
                   fixed=R.pol.baselines.predict(x,y,q),classic=R.pol.baselines.strong(x,y,q))
    hashes={}
    for k,z in curves.items():
        ensure(np.isfinite(z).all(),'trajectory')
        estimates[k]=z.max(1)
        hashes[k]=hashlib.sha256(np.ascontiguousarray(z,dtype='<f8').tobytes()).hexdigest()
    return dict(law=law,name=name,history=hist,hashes=hashes,
                predictions={k:v.tolist()for k,v in estimates.items()}),curves

def get(t,s):
    x,p,q=inputs(s)
    xx=np.vstack([x,p[:24]])
    a=C.simulate(t,xx,4800)
    return run_model(xx,q,{k:a[k]for k in ['peak','force','travel','nodes','node_names']})

def validate(pred,save):
    ys=[];times=[]
    for i,(t,s) in enumerate(cases(pred['seeds'])):
        row,curves=get(t,s)
        ensure(row==pred['cases'][i],'support or curve lock')
        q=inputs(s)[2]
        a=C.simulate(t,q,4800)
        z=next(v*1000 for k,v in R.candidates(a)if k==row['name'])
        ensure(np.allclose(a['peak'],z.max(1),atol=1e-7),'observation readout')
        y=np.stack([a['peak'],C.simulate(t,q,9600)['peak']]).reshape(2,2,64)
        ys.append(y.transpose(1,0,2).reshape(4,64).tolist())
        def speed(v):return (v[:,-1]-v[:,-25])*.2
        release=a['released']
        def metrics(v):
            return dict(curve=float(abs(v-z).mean()),last_speed=float(abs(speed(v)-speed(z)).mean()),
                violations=int((np.diff(v,n=2,axis=1).max(1)>1e-8).sum()),
                peak_at_end=int((v.argmax(1)==v.shape[1]-1).sum()),
                release_proxy_mae=float(abs(-speed(v)[release]-a['rebound'][release]).mean())
                       if release.any() else None)
        times.append(dict(task=t,enabled=row['law']['eligible'],released=int(release.sum()),
            measures={k:metrics(v)for k,v in dict(truth=z,**curves).items()}))
        if save and t=='crashbox':
            j=int(np.argmax(abs(curves['original'].max(1)-a['peak'])))
            with (base/f'example-{i//7}.npz').open('xb') as f:
                np.savez_compressed(f,q=q[j],hz=4800,truth=z[j],force=a['force'][j],
                    **{k:v[j]for k,v in curves.items()})
    return dict(y=ys,times=times)

def main(stage):
    start=time.monotonic()
    if stage=='seal':return write(base/'seal.json',manifest())
    ensure(read(base/'seal.json')==manifest(),'seal')
    p=base/'predictions.json'
    if stage=='predict':
        seeds=list(map(int,sys.stdin.read().split()))
        rows=[get(t,s)[0]for t,s in cases(seeds)]
        write(p,dict(seeds=seeds,cases=rows,seconds=time.monotonic()-start))
        return write(base/'lock.json',dict(sha256=sha(p),seal=sha(base/'seal.json')))
    ensure(read(base/'lock.json')==dict(sha256=sha(p),seal=sha(base/'seal.json')),'locked')
    pred=read(p)
    if stage=='reveal':
        truth=validate(pred,True)
        write(base/'truth.json',truth)
        a=C.judge(pred['cases'],truth['y'])
        write(base/'scores.json',dict(**a,seconds=time.monotonic()-start))
        print(a['first'],a['second'],a['eligible'])
    elif stage=='replay':
        ensure(validate(pred,False)==read(base/'truth.json'),'replay')
        print('exact',time.monotonic()-start)
    else:raise ValueError('stage')
if __name__=='__main__':main(sys.argv[1])
