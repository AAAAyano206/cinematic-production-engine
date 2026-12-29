"""Rebuild all final predictors from fresh support. Frozen outer score, new independent seeds."""
from refine import *
import blind,oracle,composer,hashlib
from data import draws,training,measure
from support import support
from decision import require,paired,ARMS,CELLS,N

def plans():
    folder=here/'generation'
    styles={k:dict(local=read(folder/(k+'-local.json')),wide=read(folder/(k+'-route.json'))['global']) for k in ('m2','cut','fresh')}
    logs=read(folder/'kernel-log.json')['results']['m2']
    parents={digest(t['body']):t['body'] for t in read(folder/'kernel-initial.json')}
    prior=[parents[logs['trials'][idx]['parent']] for idx in logs['slots']]
    globals_=[v[:1] for v in styles['m2']['wide']]
    allowed=[d['program'] for d in sorted(read(folder/'first.json'),key=lambda t:t['risk'])[:12]]
    require(all(p in allowed for p in globals_),'inconsistent global lineage')
    styles['ancestor']=dict(local=prior,wide=globals_)
    return styles

def scorestyle(plan,tr,te):
    models=[];log=[]
    for prog in plan['wide']:
        model,trace=learn(prog,tr)
        models.append(model);log.append(trace)
    local=[fit_k(p,tr) for p in plan['local']]
    low=np.min([t['public'][:2]for t in tr],axis=0)
    high=np.max([t['public'][:2]for t in tr],axis=0)
    a=np.array([t['public'][:2]for t in te])
    gate=((a>=low)&(a<=high)).all(1)
    within=np.mean([apply_k(p,k,te) for p,k in zip(plan['local'],local)],axis=0)
    outside=np.mean([apply(m,te) for m in models],axis=0)
    return np.where(gate,within,outside),dict(log=log,hashes=[digest(m) for m in models+local],inside=int(gate.sum()))
def forecasts(tr,checks,groups,query):
    # Legacy call builds fixed, reset and the strong previous non-inheriting comparator.
    old=blind.fit_models(tr,checks,query,root/'work-7')
    cal=read(here/'clock.json')
    require(calibrate()==cal,'clock provenance')
    plain=[];norm=[]
    for k in CELLS:
        public=[t['public'] for t in groups[k]['rows']]
        hz=groups[k]['rows'][0]['hz']
        plain.extend(public)
        norm.extend(align(public,hz,cal))
    examples=[dict(public=t) for t in norm]
    raw=[dict(public=t) for t in plain]
    guesses={};trace={}
    for name,plan in plans().items():
        y,trace[name]=scorestyle(plan,tr,examples+raw if name=='m2' else examples)
        guesses[name]=y[:len(plain)]
        if name=='m2':guesses['unaligned']=y[len(plain):]
    for n in ('m0','leader'):
        model,trace[n]=learn(read(here/'generation'/(n+'.json')),tr)
        guesses[n]=apply(model,examples)
    for n,src in [('legacy','cut'),('fixed','fixed'),('reset','reset')]:
        guesses[n]=blind.infer(src,old['models'][src],plain)
    require(set(ARMS)==set(guesses),'arm set')
    return guesses,dict(history=old['history'],trace=trace)

def manifest():
    files=[*sorted(here.glob('*.py')),*sorted((here/'generation').glob('*.json')),here/'clock.json',here/'plan.md',here/'blind.sha256',
           root/'batch-1.json',root/'batch-2.json',root/'seal.json',root/'verdict.json']
    return dict(current={str(f.relative_to(root)):blind.sha(f) for f in files},base=blind.manifest())
def batch(seed):
    u,v,w=np.random.SeedSequence(seed).spawn(3)
    tr=support(u,768);checks=training(v,48)
    samples=list(draws(w,N))
    groups={}
    for c,(j,hz) in zip(CELLS,[(0,4800),(0,9600),(1,4800),(1,9600)]):
        groups[c]=dict(rows=[measure(t[j],hz) for t in samples],arms={})
    guesses,trace=forecasts(tr,checks,groups,oracle.sample)
    for i,c in enumerate(CELLS):
        for name in ARMS:
            p=guesses[name][i*N:(i+1)*N]
            vals=[oracle.sample(*t['public'][:2],k,t['hz']) for t,k in zip(groups[c]['rows'],p,strict=True)]
            groups[c]['arms'][name]=dict(proposal=p.tolist(),measured=vals)
    return dict(groups=groups,training=tr,checks=checks,trace=trace,calls=816*3+len(trace['history'])*24+4*N*(3+len(ARMS)))
def check_seeds(seeds):
    require(len(set(seeds))==len(seeds)==2,'bad seeds')
    require(not set(seeds)&set(read(root/'opened.json')['seeds']),'reused')
    require([hashlib.sha256(str(i).encode()).hexdigest()for i in seeds]==(here/'blind.sha256').read_text().splitlines(),'commitment')
def run(seeds):
    start=time.monotonic()
    check_seeds(seeds);require(manifest()==read(here/'seal.json'),'seal')
    put(here/'opened.json',dict(seeds=seeds,seal=blind.sha(here/'seal.json')))
    logs=[put(here/('batch-'+str(i)+'.json'),batch(s))for i,s in enumerate(seeds,1)]
    result=paired([v['groups']for v in logs])
    require(manifest()==read(here/'seal.json'),'seal changed')
    put(here/'verdict.json',dict(**result,calls=sum(v['calls'] for v in logs),seconds=time.monotonic()-start))
    print(result['bounded_evidence'],[b['failed']for b in result['batches']])
if __name__=='__main__':
    if sys.argv[1]=='seal':put(here/'seal.json',manifest())
    if sys.argv[1]=='open':run([int(v) for v in Path(sys.argv[2]).read_text().split()])
