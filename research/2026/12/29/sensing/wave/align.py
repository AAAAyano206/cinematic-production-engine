"""Phase ablation on prior development cases. No query timings at inference."""
import research as r
import numpy as np
from pathlib import Path
import time

def warp(z,indices,inverse=False):
    timebase=np.arange(z.shape[1],dtype=float)
    mid=len(timebase)//2
    result=[]
    for a,j in zip(z,indices):
        source=[0,mid,len(timebase)-1]
        target=[0,np.clip(j,1,len(timebase)-2),len(timebase)-1]
        if inverse:source,target=target,source
        result.append(np.interp(np.interp(timebase,source,target),timebase,a))
    return np.stack(result)

def predict(x,q,z,p):
    # Use the same kernel for the peak clock, aligned displacement and absolute time ablation.
    indices=z.argmax(1)
    aligned=warp(z,indices)
    raw,_=r.predict(x,q,z,p)
    both,_=r.predict(x,q,np.column_stack([indices,aligned]),p)
    clock=both[:,0]
    retimed=warp(both[:,1:],clock,True)
    return raw,retimed,clock

def main():
    start=time.monotonic()
    old=r.read(r.work/'results.json')
    archive=r.read(r.base/'predictions.json')
    labels=r.read(r.base/'truth.json')['y']
    records=[]
    for i,(task,seed) in enumerate(r.cases(archive['seeds'])):
        x,p,q=r.inputs(seed)
        xx=np.vstack([x,p[archive['cases'][i]['points']]])
        support=r.simulate(task,xx,4800)
        _,name,z=r.choose(support)
        history=old['records'][i]['program']
        cases={}
        for k in ['first','second','cut','frozen']:
            p=history[k] if k=='cut'else history[k][0]['formula']
            cases[k]=predict(xx,q,z,p)
        test=r.simulate(task,q,4800)
        truth=1000*next(v for n,v in r.candidates(test) if n==name)
        outputs={}
        for k,(raw,adjusted,t) in cases.items():
            assert np.allclose(raw.max(1),old['records'][i]['predictions'][k],rtol=1e-7,atol=1e-7)
            outputs[k]=dict(clock_ms=float(abs(t-truth.argmax(1)).mean()/4.8),
                        raw_curve_mm=float(abs(raw-truth).mean()),aligned_curve_mm=float(abs(adjusted-truth).mean()),
                        score=r.stats(adjusted.max(1),labels[i]).tolist(),
                        raw_score=r.stats(raw.max(1),labels[i]).tolist(),
                        predictions=adjusted.max(1).tolist(),time_ms=(t/4.8).tolist(),
                        clocks_clipped=int(((t<1)|(t>z.shape[1]-2)).sum()))
        records.append(dict(task=task,extent_ms=(np.percentile(truth.argmax(1),[5,95])/4.8).tolist(),
                            history=outputs))
        if task=='crashbox':
            k=int(np.argmax(abs(cases['second'][0].max(1)-truth.max(1))))
            raw,adjusted,t=cases['second']
            with (r.work/f'phase-{i//7}.npz').open('xb')as f:
                np.savez_compressed(f,x=q[k],true_mm=truth[k],raw_mm=raw[k],retimed_mm=adjusted[k],
                                    predicted_peak_step=t[k],hz=4800)
    def scores(k,metric='score'):return np.array([a['history'][k][metric]for a in records])
    summary={}
    for k in ['first','second','cut','frozen']:
        y=scores(k,'raw_score')
        a=scores(k)
        summary[k]=dict(strict=int(r.passed(a,y).sum()),harm=int((a[...,0]>y[...,0]).sum()),
                        versus_second=int(r.passed(scores('second'),a).sum()))
    r.write(r.work/'phase.json',dict(seconds=time.monotonic()-start,summary=summary,rows=records))
    print(summary)

if __name__=='__main__':main()
