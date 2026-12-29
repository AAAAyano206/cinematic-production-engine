"""Learn local update code on signed counterfactual mistakes; no query labels at deployment."""
from program import *
def probes(Q,parent,child,scale):
    z=lang.normalize(Q)
    return dict(stiff=z[:,0],damper=z[:,1],load=z[:,2],edge=np.max(abs(z[:,:2]),1),
                phase=abs(z[:,2]),prediction=parent/scale,
                change=(child-parent)/scale,dispute=abs(child-parent)/scale,
                interaction=z[:,1]*z[:,2],coverage=np.sum(z*z,axis=1))
def local_apply(command,signals,before,after):
    key,sign,threshold=command['test']
    eligible=signals[key]*sign<=threshold
    return np.where(eligible,before+(after-before)*command['gain'],before)
@lru_cache(None)
def source(i,root_code):
    root=json.loads(root_code)
    r=corpus()[i];x,pool,q=inputs(r['seed'])
    y=np.array(r['initial']);idx=acquisition(root,x,y,pool)
    return np.vstack([x,pool[idx]]),np.r_[y,np.array(r['pool'])[idx]],q,np.ptp(y)
@lru_cache(None)
def values(root,code):
    guesses=[]
    for i in range(16):
        x,y,q,scale=source(i,root)
        guesses.append(predict(json.loads(code),x,y,q)[0])
    return np.array(guesses)
def loss(v):
    E=abs(v.reshape(4,4,4,64))
    return np.mean(E,axis=(0,2,3)),np.max(E,axis=(0,2,3)),E.mean(axis=3)
def evaluate_rule(current,proposed,truth,scale,signals,recipe,rng,mode):
    def error(q):return (np.repeat(q.reshape(16,2,64),2,axis=1)-truth)/scale[:,:,None]
    baseline=error(current)
    rates,peaks,cell=loss(baseline);best=None
    for gain in [.25,.5,.75,1.]:
        v=error(current+(proposed-current)*gain)
        harm=abs(v)-abs(baseline)
        ref=np.tile(peaks,4)[:,None,None]
        harm+=12*np.maximum(abs(v)-ref,0)
        label=(harm/np.tile(rates,4)[:,None,None]).reshape(16,2,2,64).mean(2).reshape(16,128)
        if mode=='permuted':
            label=label.reshape(16,2,64)[:,:,rng.permutation(64)].reshape(16,128)
        if mode=='uninformed':label=rng.normal(size=label.shape)
        opts=[]
        for k,x in signals.items():
            for sign in [-1,1]:
                a=sign*x.ravel()
                order=np.argsort(a,kind='stable')
                score=np.cumsum(label.ravel()[order])
                ok=np.flatnonzero((np.diff(a[order])>1e-10)&(np.arange(len(a)-1)>len(a)//8))
                if not len(ok):continue
                j=ok[np.argmin(score[ok])]
                opts.append((float(score[j]),k,sign,float((a[order[j]]+a[order[j+1]])/2)))
        _,key,sign,threshold=min(opts)
        cmd=dict(test=[key,sign,threshold],gain=gain,body=recipe)
        guess=local_apply(cmd,signals,current,proposed)
        err=error(guess);means,worst,cells=loss(err)
        eligible=bool(np.all(means<=rates+1e-12)and np.all(worst<=peaks+1e-12) and quality(cells,worst)<quality(cell,peaks)-.02)
        rank=(not eligible,quality(cells,worst))
        rec=dict(command=cmd,means=(means/rates).tolist(),peaks=(worst/peaks).tolist(),eligible=eligible,loss=rank[1],
                 changes=int(np.count_nonzero(guess!=current)))
        if best is None or rank<best[0]:best=rank,rec,guess
    return best[1:]
def train():
    archive=read(home/'learning.json')['history']
    start=archive[0]['after'][0]['body'];root=json.dumps(start,sort_keys=True)
    current=values(root,root)
    scale=np.array([source(i,root)[3]for i in range(16)])[:,None]
    Q=np.array([source(i,root)[2]for i in range(16)])
    truth=np.array([r['truth']for r in corpus()])
    log=[];pool=[item['body']for item in archive[1]['branches']['live']['tape']['rules']]
    misses=0
    for cycle in range(5):
        rng=np.random.default_rng(41107+cycle);branches={}
        preds={}
        for mode in ('live','cut','permuted','uninformed'):
            entries=[];out=[]
            for idx,body in enumerate(pool):
                if mode=='cut':
                    # Replace the inherited feature-producing component with the original source base.
                    other=body['members'][1:]
                    body=dict(**BASE,members=[BASE]+other,strategy=body['strategy'])
                proposed=values(root,json.dumps(body,sort_keys=True))
                fields=[probes(q,p,a,s)for q,p,a,s in zip(Q,current,proposed,scale)]
                signals={k:np.stack([b[k]for b in fields])for k in fields[0]}
                result,v=evaluate_rule(current,proposed,truth,scale,signals,body,rng,mode)
                entries.append(result);out.append(v)
            j=min(range(12),key=lambda j:(not entries[j]['eligible'],entries[j]['loss']))
            preds[mode]=out[j] if entries[j]['eligible'] else current
            branches[mode]=dict(options=entries,pick=j,prediction=digest(preds[mode].tolist()))
        best=branches['live'];winner=best['options'][best['pick']]
        duplicates=[k for k in ('cut','permuted','uninformed')if branches[k]['prediction']==best['prediction']]
        accepted=winner['eligible']and not duplicates
        log.append(dict(branches=branches,accepted=accepted,duplicates=duplicates))
        print(cycle,accepted,duplicates,winner['command']['test'],np.round(winner['means'],4),np.round(winner['peaks'],4),flush=True)
        if accepted:current=preds['live'];misses=0
        else:misses+=1
        if misses>=2:break
        # Rewrite the next donor pairings around the largest unresolved task loss.
        worst=int(np.argmax(winner['means']))
        order=np.argsort([e['means'][worst]+e['peaks'][worst] for e in best['options']])
        old=pool;pool=[]
        for j in range(12):
            l=old[order[j%4]];r=old[order[(j//4+1)%4]]
            pool.append(dict(**l['members'][0],strategy='classic',members=[l['members'][0],r['members'][-1],start['members'][j%len(start['members'])]]))
    return dict(root=start,log=log)
if __name__=='__main__':
    t=time.monotonic();rec=train()
    write(home/'localized.json',dict(rec,seconds=time.monotonic()-t))
