"""Evaluate joint tail/mean constraints before parent replacement, on public development only."""
from causal import *
from functools import lru_cache
@lru_cache(None)
def signed(data,i):
    row=corpus()[i];body=json.loads(data)
    x,pool,q=inputs(row['seed']);y=np.array(row['initial'])
    idx=acquisition(body,x,y,pool)
    X=np.vstack([x,pool[idx]]);Y=np.r_[y,np.array(row['pool'])[idx]]
    pred=predict(body,X,Y,q)[0]
    return np.repeat(pred.reshape(2,64),2,axis=0)
def metrics(p):
    outcomes=[]
    for i,row in enumerate(corpus()):
        x=inputs(row['seed'])[0]
        body=path_for(p,signature(x,np.array(row['initial'])))
        outcomes.append(signed(json.dumps(body,sort_keys=True),i))
    y=np.array([row['truth'] for row in corpus()])
    v=np.array(outcomes);ensure(np.isfinite(v).all(),'nonfinite response')
    err=abs(v-y);a=np.stack([err.mean(2),np.quantile(err,.95,axis=2),err.max(2),(v<0).sum(2)],axis=2)
    return a,digest(v.tolist())
def gate(parent,child):
    ensure(parent.shape==child.shape==(16,4,4),'invalid metric dimensions')
    ensure(np.isfinite(child).all() and np.isfinite(parent).all(),'invalid statistics')
    checks=child<=parent*np.array([.98,1,1,1])
    checks[:,:,0]&=parent[:,:,0]>0
    return dict(passed=int(checks.all(2).sum()),failed_by_metric=(~checks).sum((0,1)).tolist(),
                ok=bool(checks.all()),weakest=np.unravel_index(np.argmax(child[:,:,0]/np.maximum(parent[:,:,0],1e-12)),(16,4))[0].item())
def run():
    archive=seed_archive();history=[];program=[];grammar={};miss=0
    for turn in range(6):
        ref,ref_id=metrics(program)
        actual=evaluate(turn,program,archive,'live',grammar)
        cut=evaluate(turn,program,archive,'cut',grammar)
        erased=evaluate(turn,program,archive,'erase',grammar)
        groups={};rounds={}
        for name,row in [('live',actual),('cut',cut),('erase',erased)]:
            stats=[]
            for q in row['options']:
                p=program+[q['addition']];a,trace=metrics(p)
                verdict=gate(ref,a)
                stats.append(dict(verdict,program=p,predictions=trace,loss=q['metrics']['loss'],metrics=a.tolist()))
            ids=[j for j,s in enumerate(stats) if s['ok']]
            best=min(ids,key=lambda j:stats[j]['loss'])if ids else None
            groups[name]=dict(best=best,metrics=stats)
            rounds[name]=stats[best]['predictions'] if best is not None else ref_id
        k=groups['live']['best']
        accepted=k is not None and (not program or rounds['live']not in (rounds['cut'],rounds['erase']))
        after=groups['live']['metrics'][k]['program'] if accepted else program
        rules=synthesize(actual,cut,dict(grammar))if program else {}
        history.append(dict(parent=program,topic=actual['topic'],input_rules=grammar,output_rules=rules,
                            reference=ref.tolist(),arms=groups,accepted=accepted,after=after))
        for cand in actual['options']:archive.extend(cand['addition']['body']['members'])
        miss=0 if accepted else miss+1
        program=after;grammar=rules
        print(turn,actual['topic'],accepted,{k:max(t['passed']for t in g['metrics'])for k,g in groups.items()},flush=True)
        if miss>=2:break
    return history
if __name__=='__main__':
    t=time.monotonic();log=run()
    write(home/'strict.json',dict(log=log,seconds=time.monotonic()-t,checked=signed.cache_info().misses))
