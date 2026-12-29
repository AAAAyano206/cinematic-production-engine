"""Automatically rewrite production instructions after failure. Bounded developmental trial."""
import sys,json,time
from pathlib import Path
path=Path(__file__).resolve().parent
sys.path.insert(0,str(path.parent))
from repair import *

def rank(r):
    mean=np.array(r['ratio']);worst=np.array(r['peak'])
    violation=np.maximum(mean-.98,0)+np.maximum(worst-1,0)
    return (float(violation.max()),float(violation.sum()),r['loss'])
def acceptable(r):
    return r['ok'] and rank(r)[0]==0
def update(options):
    # Synthesize an ordered mutation program. For each blocked cell retain
    # the best observed instruction and program root for its observed failure.
    old=min(options,key=rank)
    violation=(np.maximum(0,np.array(old['peak'])-1)+np.maximum(0,np.array(old['ratio'])-.98)).ravel()
    actions=[];ordered=np.argsort(-violation,kind='stable')
    for j in ordered:
        def contribution(r):
            return max(0,np.array(r['peak']).ravel()[j]-1)*3+np.array(r['ratio']).ravel()[j]+rank(r)[0]
        t=min(options,key=contribution)
        b=t['recipe']
        actions.append(dict(cell=int(j),severity=float(violation[j]),donor=b['base'],op=b['instructions'][-1],source=digest(t)))
    return actions
def emit(actions,prior,features,cycle,inherit):
    # Transfer an operator, arguments, or both. Recombine with a newly mined term.
    rules=[]
    for j in range(12):
        record=actions[j%len(actions)]
        op,a,b,rate=record['op']
        _,u,v,sgn,tail=features[(j//2+cycle)%len(features)]
        if j%3==0:a,b=u,v
        elif j%3==1:b=v
        else:a=u
        if op=='shear':rate=abs(rate)*(-1 if sgn>0 else 1)
        recipe=prior[-1]['recipe'] if prior and j%2==0 and inherit else dict(base=record['donor'],instructions=[])
        rules.append(dict(base=recipe['base'],instructions=recipe['instructions']+[[op,a,b,rate]]))
    return rules

def evaluate(i,mode,y,target,unit,X,ref,rules,rng):
    # Fixed evaluator from the preceding development round.
    idx=slice(i*128,i*128+128)
    err=(y-target)*unit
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
    return options
def track(i,mode):
    bank,truth,span,_=setup(['batch-1','batch-2','dev-4027001','dev-4027002'])
    idx=slice(i*128,i*128+128);target=truth[:,idx];unit=span[:,idx]
    ref={k:bank[k][:,idx]for k in ['m2','cut','fresh']}
    X=np.stack([coordinates(source(j)[1])[1][idx]for j in range(4)])
    y=ref['m2'].copy();program=[];log=[];miss=0;actions=[]
    rng=np.random.default_rng(39201+i)
    while miss<2 and len(log)<6:
        cycle=len(log);err=(y-target)*unit
        rules,trace=propose(i,err,y,'live',program)
        if actions:
            rules=emit(actions,program,trace['top'],cycle,mode!='cut')
        variants=evaluate(i,'live',y,target,unit,X,ref,rules,rng)
        require(len(variants)==144,'incomplete cycle')
        passing=[v for v in variants if acceptable(v)]
        best=min(passing or variants,key=rank)
        new=update(variants)
        if mode=='shuffle':
            new=[new[j]for j in rng.permutation(len(new))]
        if mode=='static':
            new=[]
        old=digest(program)
        if passing:
            q=np.stack([produce(j,json.dumps(best['recipe'])) for j in range(4)])[:,idx]
            y=run_rule(y,q,channels(y,q,ref,X),best)
            program.append(best);miss=0
        else:miss+=1
        log.append(dict(before=old,after=digest(program),trace=trace,accepted=bool(passing),
                        best=best,edits_in=actions,edits_out=new,proposals=digest(variants),
                        recipes=rules,eligible=len(passing),failed_in_row=miss))
        actions=new
        print(i,mode,cycle,len(passing),round(rank(best)[0],5),flush=True)
    return dict(active=program,history=log,stop='two_rejections'if miss==2 else 'cap')
def run():
    start=time.monotonic()
    branches={m:[track(i,m)for i in [0,1]]for m in ('live','cut','shuffle','static')}
    return dict(results=branches,seconds=time.monotonic()-start)
if __name__=='__main__':put(path/'history.json',run())
