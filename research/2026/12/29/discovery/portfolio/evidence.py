"""Evolve a production table over counterfactual source measurements."""
from causal import *
def donors():
    # All measurements are public. Exclude already trained predictors and sensor thresholds.
    db=read(home/'causal.json')['log']
    archive={}
    for row in db:
        for k in ('live','cut'):
            for item in row[k]['options']:
                recipe=item['addition']['body']
                archive[digest(recipe)]=recipe
    return list(archive.values())
def features():
    return np.array([signature(inputs(r['seed'])[0],np.array(r['initial']))for r in corpus()])
def combine(left,right,rule):
    a=left.get('members',[left]);b=right.get('members',[right])
    if rule==0:parts=a[:2]+b[:2]
    elif rule==1:
        parts=[dict(a[0],code=a[0]['code'][:1]+b[0]['code'][-2:]),*b[:1]]
    else:
        parts=[dict(b[0],code=b[0]['code'][:-1]+a[0]['code'][-1:]),*a[:2]]
    return dict(**parts[0],members=parts,strategy=right.get('strategy','policy'))
def tape(parent,pool,mode,turn):
    sig=features();base=measure(parent)
    old=np.array(base['errors'])
    matrix=np.stack([measure([dict(body=b,guard=[0,1,-1])])['errors'] for b in pool])
    # New experiments target high regret, not simply high raw displacement.
    benefit=np.log((old[None]+1e-10)/(matrix+1e-10))
    topic=np.quantile(benefit,.90,axis=0)+np.log(1+old/old.mean())
    if mode=='scheduled':idx,j=turn%4,0
    else:idx,j=map(int,np.unravel_index(topic.argmax(),topic.shape))
    # Synthesize split conditions by the relationship between diagnostics and
    # measured counterfactual value, with no knowledge of target system labels.
    rng=np.random.default_rng(80071+turn)
    values=benefit.mean(2)
    if mode=='shuffled':values=values[:,rng.permutation(16)]
    if mode=='erase':values=rng.normal(size=values.shape)
    center=path_for(parent,sig[idx])
    alternatives=[]
    for a in range(sig.shape[1]):
        cut=float(np.median(sig[:,a]));sign=1 if sig[idx,a]>=cut else -1
        active=sig[:,a]*sign>=cut*sign
        gain=values[:,active].mean(1)+.15*values[:,active].min(1)
        rank=np.argsort(-gain,kind='stable')
        alternatives.append((float(gain[rank[0]]),[a,sign,cut],rank.tolist()))
    common=values.mean(1)+.17*values.min(1)
    global_order=np.argsort(-common,kind='stable').tolist()
    contexts=[(0,[0,1,-1.],global_order),*sorted(alternatives,reverse=True)[:3]]
    rules=[]
    for s,(score,guard,order) in enumerate(contexts):
        for i in range(3):
            # Learn the right donor from prior research; transfer code only.
            partner=pool[order[i]]
            if turn==0:body=partner
            else:
                left=BASE if mode=='cut' else center
                if mode=='restart':
                    left=pool[int(rng.integers(len(pool)))]
                    partner=pool[int(rng.integers(len(pool)))]
                body=combine(left,partner,i)
            rules.append(dict(guard=guard,body=body,op=i,donor=order[i]))
    return dict(index=idx,task=corpus()[idx]['task'],cell=CELLS[j],utilities=topic.tolist(),rules=rules)
def attempt(parent,pool,mode,turn):
    t=tape(parent,pool,mode,turn);base=measure(parent)
    stats=[];eligible=[]
    for j,r in enumerate(t['rules']):
        p=parent+[dict(guard=r['guard'],body=r['body'])]
        m=measure(p);stats.append(m)
        def rates(v):return np.mean(np.array(v['errors']).reshape(4,4,4),axis=(0,2))
        if m['loss']<base['loss']-.02 and np.all(rates(m)<=rates(base)+1e-12) and np.max(m['peak'])<=np.max(base['peak']):eligible.append(j)
    best=min(eligible or range(12),key=lambda j:stats[j]['loss'])
    winner=t['rules'][best]
    after=parent+[dict(guard=winner['guard'],body=winner['body'])] if eligible else parent
    return dict(tape=t,base=base,metrics=stats,eligible=eligible,selected=best,after=after)
def run():
    parent=[];history=[];pool=donors();failed=0
    for turn in range(6):
        tests={k:attempt(parent,pool,k,turn)for k in ('live','cut','erase','shuffled','restart','scheduled')}
        a=tests['live'];t=a['tape'];decision=bool(a['eligible'])
        collisions=[k for k in ['cut','erase','restart'] if parent and effective(a['after'])==effective(tests[k]['after'])]
        if collisions:decision=False
        if decision:parent=a['after'];failed=0
        else:failed+=1
        for r in t['rules']:
            if r['body'] not in pool:pool.append(r['body'])
        history.append(dict(branches=tests,collisions=collisions,accept=decision,after=parent))
        print(turn,t['task'],t['cell'],decision,collisions,a['eligible'],a['selected'],len(parent),flush=True)
        if failed>=2:break
    return history
if __name__=='__main__':
    t=time.monotonic();h=run()
    write(home/'learning.json',dict(history=h,seconds=time.monotonic()-t,distinct=arm.cache_info().misses))
