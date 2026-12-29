"""Rewrite kernel and trend constructors. Separate generation, admission and replay."""
from episodes import out
from compile import *
from functools import lru_cache
import json,sys
@lru_cache(None)
def source(i):
    name=['batch-1','batch-2','dev-4027001','dev-4027002'][i]
    d=read((here if i<2 else folder)/(name+'.json'))
    require(digest(d)==read(folder/('design-'+name+'.json'))['source'],'history changed')
    return unpack(d)
@lru_cache(None)
def produce(i,code):
    tr,te=source(i)
    return construct(tr,te,json.loads(code))[0]
def construct(tr,te,rule):
    # Rule emits nested basis programs. Metric and trend grammar may differ.
    n=len(tr)
    p,u,span,x=coordinates(tr+te)
    target=((np.array([t['truth']for t in tr])-8)/20-p[:n])/(p[:n]*(1-p[:n]))
    a,b,w,s,trend=rule['base']
    v=u+w*(1-u**2)*x[b]
    feat=[np.ones_like(u),x[a],x[b],x['l'],x['h']]
    if trend=='cross':feat.extend([x[a]*x[b],x[a]**2,x[b]**2])
    distance=[.17*x[a],.24*x[b]]
    for op,left,right,weight in rule['instructions']:
        term=x[left]*x[right]
        if op=='tensor':feat.extend([term,term*x[a],term*x[b]])
        elif op=='embed':distance.append(term*weight)
        elif op=='shear':v=v+weight*term*(1-u**2)
        elif op=='gate':feat.extend([np.maximum(0,term),abs(term)*u])
        else:raise ValueError(op)
    A=np.column_stack([s*v,*distance])
    K=kernel(A,A[:n],1)
    K[:n].flat[::n+1]+=1e-7
    inv=np.linalg.inv(K[:n]);alpha=inv@target
    val=K[n:]@alpha
    q=v if trend=='phase' else u
    trials=[]
    for depth in (2,4,6):
        B=np.column_stack([q**k*z for k in range(depth+1)for z in feat])
        H=inv@B[:n]
        C=np.linalg.solve(B[:n].T@H+np.eye(H.shape[1])*1e-6,H.T)
        beta=C@target
        cv=(alpha-H@beta)/np.maximum(np.diag(inv)-(H*C.T).sum(1),1e-8)
        loss=abs(cv*p[:n]*(1-p[:n])*span[:n])
        pred=val+(B[n:]-K[n:]@H)@beta
        trials.append((float(loss.mean()+.02*loss.max()),depth,pred))
    _,depth,z=min(trials,key=lambda t:t[0])
    return np.clip(8+20*(p[n:]+z*p[n:]*(1-p[n:])),8,28),dict(depth=depth,loss=[t[0]for t in trials])
def stats(e):
    v=abs(e.reshape(4,2,64))
    return v.mean(2),v.max(2),(v<=1).sum(2)
def risk(e,old):
    a,b,c=stats(e);mu,mx,hits=stats(old)
    rat=a/mu;worst=b/mx
    ok=bool((rat<=1).all() and (worst<=1).all() and (c>=hits).all() and rat.mean()<.98)
    return dict(ok=ok,ratio=rat.tolist(),peak=worst.tolist(),
                loss=float(rat.mean()+.3*rat.max()+.2*worst.max()+np.maximum(0,worst-1).sum()+np.maximum(0,rat-1).sum()))
def propose(i,err,base,mode,prev):
    # Use historical errors to choose both donor programs and an expression
    # to extend their kernels. No prediction weights leave the episode.
    idx=slice(i*128,i*128+128)
    bank,truth,span,_=setup(['batch-1','batch-2','dev-4027001','dev-4027002'])
    ok=err.copy()
    rng=np.random.default_rng(39127+i+10*len(prev))
    if mode=='shuffle':
        ok=ok.reshape(4,2,64)[:,:,rng.permutation(64)].reshape(4,128)
    if mode=='reset':ok=(bank['m2'][:,idx]-truth[:,idx])*span[:,idx]
    z=np.stack([bank[str(j)][:,idx] for j in range(48)])
    dirs=(z-base)*span[:,idx]
    scale=abs(ok).mean(1,keepdims=True)
    scores=(abs((ok+.5*dirs)/scale).mean(2)+.03*abs((ok+.5*dirs)/scale).max(2)).mean(1)
    donors=np.argsort(scores)[:8].tolist()
    if mode=='discard':donors=rng.permutation(48)[:8].tolist()
    # Discover nonlinear terms correlated with failures, normalized by block.
    columns=[coordinates(source(j)[1])[3] for j in range(4)]
    pairs=[]
    from itertools import combinations_with_replacement
    for a,b in combinations_with_replacement('sdkzicvlfh',2):
        x=np.stack([(v[a]*v[b])[idx] for v in columns])
        x-=x.mean(1,keepdims=True)
        corr=x/(x.std(1,keepdims=True)+1e-6)
        signed=float((corr*ok/scale).mean())
        tail=float((corr*abs(ok)/scale).mean())
        pairs.append((max(abs(signed),abs(tail)),a,b,signed,tail))
    pairs.sort(reverse=True)
    if mode=='discard':rng.shuffle(pairs)
    proposals=[]
    for j in range(12):
        _,a,b,sign,tail=pairs[(j//2)%6]
        op=['tensor','embed','gate','shear'][(j+len(prev))%4]
        weight=.12 if op=='embed' else (-.04 if sign>0 else .04)
        body=dict(base=dictionary()[donors[j%8]],instructions=[])
        if j%2==0 and prev and mode!='reset':
            body=prev[-1]['recipe']
        proposals.append(dict(base=body['base'],instructions=body['instructions']+[[op,a,b,weight]]))
    return proposals,dict(error=digest(ok.tolist()),top=pairs[:6],donors=donors)
def learn_domain(i,mode):
    bank,truth,span,_=setup(['batch-1','batch-2','dev-4027001','dev-4027002'])
    idx=slice(i*128,i*128+128)
    y=bank['m2'][:,idx].copy();target=truth[:,idx];unit=span[:,idx]
    history=[];active=[]
    for step in range(2):
        err=(y-target)*unit
        rules,trace=propose(i,err,y,mode,active)
        options=[]
        for algorithm in rules:
            q=np.stack([produce(j,json.dumps(algorithm)) for j in range(4)])[:,idx]
            for w in [.25,.5,.75,1.]:
                guess=y+(q-y)*w
                options.append(dict(recipe=algorithm,w=w,**risk((guess-target)*unit,err)))
        best=min(options,key=lambda t:(not t['ok'],t['loss']))
        history.append(dict(trace=trace,options=options,best=best))
        print(i,mode,step,best['ok'],round(best['loss'],5),best['recipe'],flush=True)
        # Preserve raw challengers for diagnosis. Never promote a rejected edit.
        if not best['ok']:break
        q=np.stack([produce(j,json.dumps(best['recipe'])) for j in range(4)])[:,idx]
        y+=(q-y)*best['w'];active.append(best)
    return dict(active=active,history=history)
if __name__=='__main__':
    start=time.monotonic()
    plans_={m:[learn_domain(i,m) for i in range(2)]for m in ('live','reset','shuffle','discard')}
    put(out/'archive.json',dict(results=plans_,seconds=time.monotonic()-start))
