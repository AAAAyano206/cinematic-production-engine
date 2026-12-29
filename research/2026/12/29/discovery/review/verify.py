"""Read-only audit. Use --physics to repeat all distinct support and test calls."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from blind import *
from worker import pick,estimate
from transfer import compare,freeze
import researcher
folder=ROOT/'results'
def packets():return [read(folder/f'pred-{i}-{task}.json')for i in (1,2)for task in TEST]
def verify(physical=False):
    start=time.monotonic()
    seeds=read(folder/'opened.json')['seeds']
    check(seeds)
    ensure(sha(ROOT/'seal.json')=='ac5056ce9c33411e6c94a89a575f3bbe7e5c3f7be824a87b3db77a050948e578','wrong seal')
    generations=researcher.run()
    ensure(digest(generations)==digest(read(folder/'search.json')['branches']),'search')
    common=compare(generations)
    ensure(digest(common)==digest(read(folder/'controls.json')['branches']),'same parent')
    ensure(freeze(generations,common)==read(folder/'controls.json')['programs'],'transfer')
    packets_=packets()
    observations=read(folder/'observations.json')
    ensure(observations['lock']==[digest(p)for p in packets_]==read(folder/'predictions.json')['lock'],'lock')
    ys=observations['values'];ps=programs()
    count=0;seen=set();queries=0;calls=0;max_error=0
    for row in read(folder/'source.json')['rows']:
        x,t,q=inputs(row['seed']);seen.update(tuple(a) for a in np.vstack([x,t,q]))
    for p,child,y in zip(packets_,[s for seed in seeds for s in np.random.SeedSequence(seed).spawn(2)],ys,strict=True):
        x,pool,q=inputs(child)
        ensure([x.tolist(),pool.tolist(),q.tolist()]==[p[k]for k in ['x','pool','q']],'wrong stream')
        for a in np.vstack([x,pool,q]):
            ensure(tuple(a) not in seen,'input reused');seen.add(tuple(a))
        y0=np.array(p['initial']);cache={}
        for key,rec in p['arms'].items():
            ids,info=pick(key,ps[key],x,y0,pool)
            ensure(ids==rec['indices']and digest(info)==digest(rec['log']),'sampling differs')
            for j,v in zip(ids,rec['bought'],strict=True):ensure(cache.setdefault(j,v)==v,'different values')
            Y=np.r_[y0,rec['bought']];X=np.vstack([x,pool[ids]])
            pred,trace=estimate(key,ps[key],X,Y,q)
            ensure(pred.tolist()==rec['pred']and digest(trace)==digest(rec['trace']),'fit differs')
            count+=len(pred);queries+=len(Y)
        ensure(len(cache)+24==p['calls'],'cache')
        calls+=p['calls']+256
        if physical:
            new=simulate(p['task'],np.vstack([x,pool[list(cache)]]),4800)
            responses=target(p['task'],q)
            max_error=max(max_error,float(abs(new-np.r_[y0,list(cache.values())]).max()),float(abs(responses-y).max()))
            ensure(max_error<1e-9,'physics')
    scorecard=read(folder/'verdict.json')
    ensure(scorecard.pop('calls')==calls,'calls');scorecard.pop('seconds')
    ensure(score(packets_,ys)==scorecard,'judgment')
    return dict(reconstructed_predictions=count,label_exposures=queries,distinct_support_and_test=calls,
                physics=physical,max_abs_mm=max_error if physical else None,seconds=time.monotonic()-start)
if __name__=='__main__':print(json.dumps(verify('--physics'in sys.argv)))
