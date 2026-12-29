"""Commit every prediction before the first evaluation solve, both batches."""
from lab import *
import subprocess as sp
import hashlib,time,json,os

def manifest():
    files=[*sorted((ROOT/'code').glob('*.py')),ROOT/'commit.sha256',ROOT/'plan.md',
           ROOT/'protocol.md',ROOT/'active.md',OUT/'development.json',OUT/'active.json',
           *(OLD/'code'/f'{name}.py' for name in ('design','language','baselines','intervals','forward')),
           OLD/'portfolio/holdout.py']
    return {str(p.relative_to(ROOT.parent)):sha(p) for p in files}

def run_worker(x,p,q,initial,provide,program,mode,locked):
    def send(**data):
        child.stdin.write(json.dumps(data,allow_nan=False,default=lambda a:a.tolist())+'\n')
        child.stdin.flush()
    def receive():return json.loads(child.stdout.readline())
    with sp.Popen([sys.executable,'-B',str(ROOT/'code/worker.py')],stdin=sp.PIPE,
                  stdout=sp.PIPE,text=True)as child:
        send(x=x,pool=p,y=initial['peak'][:,0],program=program,mode=mode,locked=locked)
        pair=receive()['pair']
        ensure(len(pair)==len(set(pair))<=2 and set(pair)<=set(GROUPS),'unpaid sensor')
        send(**{k:initial[k]for k in pair})
        idx=receive()['buy']
        ensure(len(idx)==len(set(idx))==24 and all(type(i)==int and 0<=i<192 for i in idx),'purchase')
        added=provide(idx)
        send(q=q,data={k:added[k]for k in ['peak',*pair]})
        ans=receive()
        ensure(child.wait(timeout=15)==0,'worker')
        for k in ('guard','local','raw'):
            if k in ans:
                a=np.asarray(ans[k])
                ensure(a.shape==(128,) and np.isfinite(a).all(),'invalid output')
        return dict(pair=pair,buy=idx,**ans)

def case(task,seed,banks):
    x,p,q=inputs(seed)
    cache={}
    initial=features(measure(task,x,4800))
    def provide(idx):
        missing=sorted(set(idx)-cache.keys())
        if missing:
            new=features(measure(task,p[missing],4800))
            for j,i in enumerate(missing):cache[i]={k:v[j] for k,v in new.items()}
        return {k:np.stack([cache[i][k]for i in idx])for k in initial}
    rows={}
    for mode in ('fixed','classic'):
        rows[mode]=run_worker(x,p,q,initial,provide,banks['A']['start'],mode,None)
    for key,methods in banks.items():
        for name,program in methods.items():
            rows[key+name]=run_worker(x,p,q,initial,provide,program,'full',None)
        for mode in ('peak','static','shuffle','passive','matched-peak','matched-static','matched-shuffle'):
            locked=rows[key+'second']['buy'] if mode.startswith('matched-')else None
            rows[key+mode]=run_worker(x,p,q,initial,provide,methods['second'],mode.split('-')[-1],locked)
    return dict(task=task,rows=rows,unique=24+len(cache),input=digest([a.tolist()for a in (x,p,q)]))

def verify(seeds):
    ensure(read(ROOT/'seal.json')==manifest(),'source changed')
    ensure(len(seeds)==len(set(seeds))==2 and all(0<n<2**128 for n in seeds),'two seeds')
    ensure([hashlib.sha256(str(a).encode()).hexdigest()for a in seeds]==
           (ROOT/'commit.sha256').read_text().split(),'commitment')

def batch(seeds):
    for seed in seeds:
        yield from zip(TEST,np.random.SeedSequence(seed).spawn(2))

def predict(seeds):
    verify(seeds)
    path=OUT/'predictions.json'
    ensure(not path.exists() and not (OUT/'truth.json').exists(),'no overwrite')
    banks={a:read(OUT/(b+'.json'))['methods'] for a,b in [('A','development'),('B','active')]}
    start=time.monotonic()
    rows=[case(t,s,banks)for t,s in batch(seeds)]
    write(path,dict(seeds=seeds,cases=rows,seconds=time.monotonic()-start))
    write(OUT/'lock.json',dict(predictions=sha(path),seal=sha(ROOT/'seal.json')))
    print('locked',sha(path))

def reveal():
    path=OUT/'predictions.json'
    lock=read(OUT/'lock.json')
    ensure(lock==dict(predictions=sha(path),seal=sha(ROOT/'seal.json')),'unlocked')
    seeds=read(path)['seeds']
    verify(seeds)
    sys.path.insert(0,str(OLD/'portfolio'))
    import holdout
    start=time.monotonic()
    rows=[]
    for i,(t,s) in enumerate(batch(seeds)):
        x,p,q=inputs(s)
        y=truth(t,q)
        for j,hz in enumerate((4800,9600)):
            ensure(np.array_equal(y[[j,j+2]].ravel(),holdout.response(t,q,hz)),'legacy mismatch')
            if i<2:
                a=measure(t,x[:3],hz)
                with (OUT/f'{t}-{hz}.npz').open('xb')as f:np.savez_compressed(f,x=x[:3],hz=hz,**a)
        rows.append(y.tolist())
    write(OUT/'truth.json',dict(lock=lock,y=rows,seconds=time.monotonic()-start))
if __name__=='__main__':
    if sys.argv[1]=='seal':write(ROOT/'seal.json',manifest())
    elif sys.argv[1]=='predict':predict(list(map(int,sys.stdin.read().split())))
    elif sys.argv[1]=='reveal':reveal()
    else:raise ValueError('stage')
