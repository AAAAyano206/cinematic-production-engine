"""One-shot blind evaluation of frozen methods. Separate fitting and scoring."""
import hashlib,time,json,sys
from pathlib import Path
import numpy as np
import composer,oracle
from data import draws,measure,put,root,training
from support import support
from gate import ARMS,CELLS,N,paired,require
legacy=root.parent/'2026-12-29-recursion/code'
sys.path.insert(0,str(legacy))
import proposer as old

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def manifest():
    paths=[*sorted((root/'code').glob('*.py')),*sorted(root.glob('work-*/*.json')),
           *sorted(root.glob('work-*/*.py')),*sorted(root.glob('work-*/source/*.py')),
           root/'plan.md',root/'blind.sha256',legacy/'proposer.py',
           root/'dev.json',root/'edges.json',root/'collar.json']
    return dict(files={str(p.relative_to(root.parent)):sha(p) for p in paths},environment=oracle.dependencies())
def check_seeds(seeds):
    require(len(seeds)==len(set(seeds))==2,'seed count')
    require([hashlib.sha256(str(s).encode()).hexdigest() for s in seeds]==(root/'blind.sha256').read_text().splitlines(),'commitment')
def fit_models(tr,checks,query,folder):
    x=[r['public'] for r in tr];y=[r['truth'] for r in tr]
    models={'fixed':old.retrain(x,y)}
    history=[];parent=old.seed();block=[];miss=0
    # Historical reset: fit weights, no inherited grammar. Additional development checks only for this comparator.
    for step in range(4):
        child,why=old.edit(parent,x,y,block,False)
        batch=checks[12*step:12*(step+1)]
        def test(prog):
            v=old.propose(prog,[t['public'] for t in batch])
            z=[query(*t['public'][:2],x,t['hz']) for x,t in zip(v,batch)]
            d=abs(np.array(z)-[t['public'][4] for t in batch])
            return dict(mean=float(d.mean()),worst=float(d.max()),measured=z,proposal=v.tolist())
        a,b=test(parent),test(child)
        passed=b['mean']<=.98*a['mean'] and b['worst']<=a['worst']
        history.append(dict(before=a,after=b,why=why,accepted=passed))
        if passed:parent=child;miss=0
        else:block.append(why['chosen']);miss+=1
        if miss==2:break
    models['reset']=parent;log={}
    for name in ['m0','ancestor','m2','cut','leader']:
        plan=read(folder/(('m1' if name=='leader' else name)+'.json'))
        models[name],log[name]=composer.generate(plan,tr)
    require(read(folder/'m2.json')[:1]==read(folder/'ancestor.json'),'false lineage')
    require(len({composer.digest(log[k]['candidates']) for k in ['m0','ancestor','m2','cut']})==4,'no change')
    return dict(models=models,log=log,history=history)
def infer(name,model,public):
    if name in ('fixed','reset'):return old.propose(model,public)
    return composer.estimate(model,[dict(public=t) for t in public])
def batch(seed,folder):
    streams=np.random.SeedSequence(seed).spawn(3)
    tr=support(streams[0]);check=training(streams[1],48)
    built=fit_models(tr,check,oracle.sample,folder)
    # A clean invocation of the generator per batch. Do not pass hidden values to predictors.
    tasks=list(draws(streams[2],N))
    groups={}
    for c,(j,hz) in zip(CELLS,[(0,4800),(0,9600),(1,4800),(1,9600)]):
        rows=[measure(t[j],hz) for t in tasks]
        arms={}
        for n in ARMS:
            v=infer(n,built['models'][n],[t['public'] for t in rows])
            z=[oracle.sample(*r['public'][:2],x,hz) for r,x in zip(rows,v,strict=True)]
            arms[n]=dict(proposal=v.tolist(),measured=z)
        groups[c]=dict(rows=rows,arms=arms)
    return dict(training=tr,checks=check,fit=built,groups=groups,calls=3*(len(tr)+len(check))+24*len(built['history'])+4*N*(3+len(ARMS)))
def run(seeds):
    start=time.monotonic()
    check_seeds(seeds)
    require(read(root/'seal.json')==manifest(),'seal')
    put(root/'opened.json',dict(seeds=seeds,seal=sha(root/'seal.json')))
    files=[put(root/('batch-'+str(i)+'.json'),batch(seed,root/'work-7')) for i,seed in enumerate(seeds,1)]
    require(read(root/'seal.json')==manifest(),'changed')
    result=paired([u['groups'] for u in files])
    put(root/'verdict.json',dict(**result,seconds=time.monotonic()-start,calls=sum(u['calls'] for u in files)))
    print(result['bounded_evidence'],[b['failed'] for b in result['batches']])
if __name__=='__main__':
    if sys.argv[1]=='seal':put(root/'seal.json',manifest())
    elif sys.argv[1]=='open':run([int(v) for v in Path(sys.argv[2]).read_text().split()])
    else:raise ValueError('seal/open only')
