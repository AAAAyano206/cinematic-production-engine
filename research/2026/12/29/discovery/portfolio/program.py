"""Induce candidate-generator subroutines from counterfactual outcomes on source systems."""
from episodes import *
from functools import lru_cache
import language as lang,baselines
from researcher import BASE,draw,choose,KINDS,ASK,OPS,LINKS
def signature(x,y):
    z=lang.normalize(x)
    A=np.column_stack([np.ones(len(y)),z])
    q=np.linalg.lstsq(A,y,rcond=None)[0]
    residual=y-A@q
    scale=float(np.ptp(y))+1e-10
    return [float(np.linalg.norm(residual)/scale),float(abs(q[0])/scale),float(abs(q[1])/scale),
            float(abs(q[2])/scale),float(abs(q[3])/scale),float(abs(residual).max()/scale),
            float(abs(np.corrcoef(z[:,2],residual**2)[0,1]))]
def path_for(program,feat):
    out=BASE
    for cmd in program:
        j,sign,cut=cmd['guard']
        if sign*(feat[j]-cut)>=0:out=cmd['body']
    return out
def acquisition(body,x,y,pool):
    if body.get('strategy')=='classic':return baselines.acquire(x,y,pool,24).tolist()
    return lang.select(body,x,y,pool,24)[0]
def predict(body,x,y,q):
    # A generator can synthesize alternative coordinate rules on the support.
    candidates=body.get('members',[body])
    trials=[lang.fit(g,x,y,q)for g in candidates]
    err=np.array([min(t[3]['loss'])for t in trials])
    weights=1/np.maximum(err,1e-10)**2;weights/=weights.sum()
    return weights@np.stack([t[0]for t in trials]),dict(coeff=weights.tolist(),trees=[t[3]for t in trials])
@lru_cache(None)
def corpus():
    return read(home/'sources.json')['episodes']
@lru_cache(None)
def arm(data,i):
    g=json.loads(data)
    r=corpus()[i];x,pool,q=inputs(r['seed']);y=np.array(r['initial'])
    idx=acquisition(g,x,y,pool)
    X=np.vstack([x,pool[idx]]);Y=np.r_[y,np.array(r['pool'])[idx]]
    f,trace=predict(g,X,Y,q)
    err=np.repeat(f.reshape(2,64),2,axis=0)-r['truth']
    return abs(err)/np.ptp(y)
def assess(program):
    blocks=[]
    for i,row in enumerate(corpus()):
        x=inputs(row['seed'])[0];sig=signature(x,np.array(row['initial']))
        body=path_for(program,sig)
        blocks.append(arm(json.dumps(body,sort_keys=True),i))
    e=np.array(blocks)
    return e.mean(2),e.max(2)
def quality(e,peak):
    a=e.reshape(4,4,4).mean(0)
    return float(np.log(a+1e-10).mean()+.3*np.log(a.max())+.17*np.log(peak.max()))
def edit(base,old,focus,rng,reset=False):
    # Generated subroutine can replace a subtree or rewrite the ensemble generator.
    p=choose(rng,old);q=choose(rng,old);r=draw(rng)
    mode=choose(rng,['join','rewrite','forget','graft'])
    kind=choose(rng,KINDS);ask=[choose(rng,ASK),choose(rng,ASK)]
    strategy=choose(rng,['classic','policy'])
    k=int(rng.integers(1,4));fresh=[draw(rng)for _ in range(k)]
    if reset:p=dict(code=fresh,kind=kind,ask=ask);q=BASE
    prior=base.get('members',[base])
    if mode=='forget':code=fresh
    elif mode=='graft':code=p['code'][:1]+q['code'][-1:]
    elif mode=='join':code=prior[0]['code'][-2:]+[r]
    else:code=p['code'][:-1]+[r]
    child=dict(code=code,ask=ask,kind=kind)
    extra=[dict(code=q['code'],kind=q['kind'],ask=q['ask'])]
    if mode=='join':extra=extra+prior[:2]
    if mode=='forget':extra=[]
    return dict(**child,strategy=strategy,members=[child,*extra]),mode
def measure(program):
    e,m=assess(program);return dict(loss=quality(e,m),errors=e.tolist(),peak=m.tolist())
def seed_archive():
    log=read(ROOT/'results/search.json')['branches']
    return [t['program']for b in log.values() for h in b[:3]for t in h['candidates']]
def cycle(program,turn,mode,archive,prior):
    rng=np.random.default_rng(8129+turn)
    old=np.array(prior['errors']);worst=np.array(prior['peak'])
    group=old.reshape(4,4,4).mean(0)
    t,j=map(int,np.unravel_index(np.argmax(group),group.shape))
    if mode=='scheduled':t,j=turn%4,0
    support=[k for k in range(len(old)) if k%4==t]
    focus=max(support,key=lambda k:old[k,j])
    sig=np.array([signature(inputs(r['seed'])[0],np.array(r['initial']))for r in corpus()])
    pool=archive
    if mode=='erase':pool=seed_archive()
    # Score policies by observed regret specifically on the autonomous research topic.
    rank=lambda p:np.mean([arm(json.dumps(p,sort_keys=True),k)[j].mean() for k in support])
    selected=sorted(pool,key=rank)[:8] if mode!='restart' else pool[:8]
    center=path_for(program,sig[focus])
    if mode in ('cut','restart'):center=BASE
    # Learn which diagnostics distinguish failure from well covered cases.
    effects=abs(np.corrcoef(sig.T,old[:,j])[-1,:-1])
    columns=np.argsort(-effects,kind='stable').tolist()
    options=[]
    for m in range(12):
        rule,op=edit(center,selected,focus,rng,mode=='restart')
        axis=columns[m%len(columns)]
        threshold=float(np.median(sig[:,axis]))
        side=1 if sig[focus,axis]>=threshold else -1
        if m<4:threshold=-1.;side=1
        addition=dict(guard=[axis,side,threshold],body=rule)
        trial=program+[addition]
        info=measure(trial)
        relative=np.array(info['errors']).reshape(4,4,4).mean(0).mean(1)/group.mean(1)
        admitted=bool(info['loss']<prior['loss']-.02 and relative.max()<=1+1e-10 and np.max(info['peak'])<=worst.max()+1e-10)
        options.append(dict(edit=op,addition=addition,metrics=info,admit=admitted))
    eligible=[k for k,q in enumerate(options) if q['admit']]
    k=min(eligible or range(12),key=lambda k:options[k]['metrics']['loss'])
    return dict(parent=program,topic=[SOURCE[t],CELLS[j]],focus=focus,axis_order=columns,
                donors=selected,options=options,best=k,accept=bool(eligible))
def track(mode):
    program=[];archive=seed_archive();base=measure(program);log=[];fails=0
    for turn in range(6):
        row=cycle(program,turn,mode,archive,base)
        for item in row['options']:
            archive.extend(item['addition']['body']['members'])
        best=row['options'][row['best']]
        if row['accept']:
            program=program+[best['addition']];base=best['metrics'];fails=0
        else:fails+=1
        log.append(dict(row,after=program))
        print(mode,turn,row['topic'],row['accept'],best['edit'],round(best['metrics']['loss'],4),len(program),flush=True)
        if fails>=2:break
    return log
if __name__=='__main__':
    t=time.monotonic();db={k:track(k)for k in ('live','cut','erase','restart','scheduled')}
    write(home/'archive.json',dict(arms=db,seconds=time.monotonic()-t,computed=arm.cache_info().misses))
