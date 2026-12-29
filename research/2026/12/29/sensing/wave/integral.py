"""Identify finite-difference equations in paid traces. Independent of task names."""
import research as r
import numpy as np
import time

def discover(a,z):
    # z in mm, not SI. Coefficient includes inverse mass, unit conversion and dt².
    change=np.diff(z,n=2,axis=1)
    f=a['force']
    trials=[]
    for lag in range(f.shape[1]-change.shape[1]+1):
        X=f[:,lag:lag+change.shape[1]]
        beta=float((change*X).sum()/max(1.e-14,(X*X).sum()))
        error=np.linalg.norm(change-beta*X)/max(1.e-12,np.linalg.norm(change))
        trials.append([float(error),lag,beta])
    err,lag,beta=min(trials)
    start=np.diff(z[:,:2])[:,0]
    end=np.diff(z[:,-2:])[:,0]
    return dict(laws=trials,error=err,lag=lag,beta=beta,eligible=bool(
        err<1e-6 and beta<0 and (start>0).all() and (end<=0).all()
        and (abs(end)<=start+1e-7).all() and abs(z[:,0]).max()<1.e-8))

def infer(x,q,a,z,p,law,mode):
    if not law['eligible']:return r.predict(x,q,z,p)[0]
    step=z[:,1]-z[:,0]
    lag=law['lag']
    f=a['force'][:,lag:lag+z.shape[1]-2]
    ratio=-law['beta']*f.sum(1)/step
    # Learn the shape of impulse separately from the total and the incoming velocity.
    cdf=f.cumsum(1)/np.maximum(f.sum(1)[:,None],1.e-12)
    target=np.column_stack([step,ratio,cdf])
    result=r.predict(x,q,target,p)[0]
    v0=np.maximum(0,result[:,0])
    total=result[:,1]
    c=result[:,2:]
    if mode=='project':
        total=np.clip(total,1,2)
        c=np.maximum.accumulate(np.clip(c,0,1),axis=1)
        c[:,-1]=1.
    v=np.column_stack([v0,v0[:,None]*(1-total[:,None]*c)])
    return np.column_stack([np.zeros(len(q)),np.cumsum(v,axis=1)])

def solve(x,q,a,prog):
    _,name,z=r.choose(a)
    law=discover(a,z)
    models={'original':r.predict(x,q,z,prog['second'][0]['formula'])[0]}
    for name2 in ('first','second','cut','frozen'):
        p=prog[name2] if name2=='cut' else prog[name2][0]['formula']
        models[name2]=infer(x,q,a,z,p,law,'project')
    models['free']=infer(x,q,a,z,prog['second'][0]['formula'],law,'free')
    return name,law,models

def main():
    start=time.monotonic()
    path=r.work
    old=r.read(path/'results.json')
    archive=r.read(r.base/'predictions.json')
    y=r.read(r.base/'truth.json')['y']
    rows=[]
    for i,(task,seed)in enumerate(r.cases(archive['seeds'])):
        x,p,q=r.inputs(seed)
        xx=np.vstack([x,p[archive['cases'][i]['points']]])
        a=r.simulate(task,xx,4800)
        name,law,models=solve(xx,q,a,old['records'][i]['program'])
        truth=next(v for label,v in r.candidates(r.simulate(task,q,4800))if name==label)*1000
        report={}
        for k,z in models.items():
            report[k]=dict(curve=float(abs(z-truth).mean()),peak=r.stats(z.max(1),y[i]).tolist(),
                mean=float(abs(z.max(1)-truth.max(1)).mean()),peak_at_end=int((z.argmax(1)==z.shape[1]-1).sum()),
                reversal=int((np.diff(z,n=2,axis=1).max(1)>1e-8).sum()))
        rows.append(dict(task=task,law=law,scores=report))
        if task=='crashbox':
            ix=int(np.argmax(abs(models['original'].max(1)-truth.max(1))))
            with (path/f'integral-{i//7}.npz').open('xb')as f:
                np.savez_compressed(f,truth=truth[ix],hz=4800,x=q[ix],**{k:v[ix]for k,v in models.items()})
        print(task,law['eligible'],law['lag'],*[round(report[k]['mean'],4) for k in ('original','free','second','cut')])
    r.write(path/'integral.json',dict(seconds=time.monotonic()-start,rows=rows))
if __name__=='__main__':main()
