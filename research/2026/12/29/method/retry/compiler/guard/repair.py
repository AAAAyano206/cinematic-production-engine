"""Learn abstention expressions from rejected edits; recompile after each decision."""
from evolve import *
def channels(base,q,bank,X):
    gap=q-base
    return dict(delta=abs(gap),distance=abs(q-bank['cut']),dispersion=abs(base-bank['fresh']),
                agree=gap*(bank['fresh']-base),phase=X,edge=abs(X),contrast=abs(bank['cut']-bank['fresh']))
def run_rule(before,q,features,node):
    live=np.ones_like(q,dtype=bool)
    for field,sign,threshold in node['guard']:
        live&=features[field]*sign<=threshold
    return np.where(live,before+(q-before)*node['w'],before)
def repair(mode,i):
    idx=slice(i*128,i*128+128)
    bank,truth,span,_=setup(['batch-1','batch-2','dev-4027001','dev-4027002'])
    ref={k:bank[k][:,idx]for k in ['m2','cut','fresh']}
    X=np.stack([coordinates(source(j)[1])[1][idx]for j in range(4)])
    y=ref['m2'].copy();target=truth[:,idx];unit=span[:,idx]
    history=[];active=[]
    rng=np.random.default_rng(683945+i)
    for step in range(2):
        err=(y-target)*unit
        rules,trace=propose(i,err,y,mode,active)
        options=[]
        for j,algorithm in enumerate(rules):
            q=np.stack([produce(b,json.dumps(algorithm)) for b in range(4)])[:,idx]
            features=channels(y,q,ref,X)
            # Recursively extend the admissible edit with a predicate discovered
            # from individual regressions. Protect the full four-cell block when
            # scrambling the association between errors and public features.
            for w in [.25,.5,.75,1.]:
                node=dict(recipe=algorithm,w=w,guard=[])
                for round_ in range(3):
                    attempt=run_rule(y,q,features,node)
                    costs=(attempt-target)*unit
                    verdict=risk(costs,err)
                    row=dict(**node,**verdict)
                    options.append(row)
                    if round_==2:break
                    damage=abs(costs)-abs(err)
                    cap=abs(err).reshape(4,2,64).max(2).repeat(64,axis=1)
                    damage+=np.maximum(0,abs(costs)-cap)*22
                    if mode=='shuffle':
                        damage=damage.reshape(4,2,64)[:,:,rng.permutation(64)].reshape(4,128)
                    if mode=='discard':
                        damage=rng.normal(size=damage.shape)
                    # Ask which executable guard best separates present failures
                    # while preserving opportunities. Thresholds arise from
                    # feature values; they are never based on any future task.
                    utility=damage/np.maximum(1e-8,abs(err).mean(1,keepdims=True))
                    candidates=[]
                    for name,col in features.items():
                        for sign in [-1,1]:
                            a=(col*sign).ravel()
                            order=np.argsort(a,kind='stable')
                            score=np.cumsum(utility.ravel()[order])
                            valid=np.flatnonzero((np.diff(a[order])>0)&(np.arange(len(a)-1)>=len(a)//4))
                            if not len(valid):continue
                            z=valid[np.argmin(score[valid])]
                            cut=float((a[order[z]]+a[order[z+1]])*.5)
                            candidates.append((float(score[z]),name,sign,cut))
                    _,name,sign,cut=min(candidates)
                    node=dict(node,guard=node['guard']+[[name,sign,cut]])
        best=min(options,key=lambda t:(not t['ok'],t['loss']))
        history.append(dict(trace=trace,options=options,best=best))
        print(i,mode,step,best['ok'],round(best['loss'],5),best['guard'],flush=True)
        if not best['ok']:break
        q=np.stack([produce(j,json.dumps(best['recipe']))for j in range(4)])[:,idx]
        y=run_rule(y,q,channels(y,q,ref,X),best)
        active.append(best)
    return dict(active=active,history=history)
def search():
    results={m:[repair(m,i) for i in range(2)] for m in ['live','reset','shuffle','discard']}
    return results
if __name__=='__main__':
    start=time.monotonic();rec=search()
    put(out/'repaired.json',dict(results=rec,seconds=time.monotonic()-start))
