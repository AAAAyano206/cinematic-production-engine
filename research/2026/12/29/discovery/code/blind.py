"""Lock all proposals before labels. Use caches only for identical support inputs."""
from design import *
from judge import score,ARMS
import subprocess,time
def manifest():
    sys.path.insert(0,str(ROOT.parent/'2026-12-29-method/code'))
    import oracle
    sys.path.pop(0)
    files=[*sorted((ROOT/'code').glob('*.py')),ROOT/'commit.sha256',ROOT/'plan.md',ROOT/'protocol.md',
           *[ROOT/'results'/f for f in ['source.json','search.json','controls.json']]]
    return dict(files={str(f.relative_to(ROOT)):sha(f)for f in files},physics=oracle.dependencies())
def programs():
    p=read(ROOT/'results/controls.json')['programs']
    for a in ('classic-fit','classic-design','passive'):p[a]=p['m3']
    p.update(fixed=None,classic=None)
    p['parent-design']=[p['m2'],p['m3']]
    p['parent-fit']=[p['m3'],p['m2']]
    ensure(set(p)==set(ARMS),'arm mismatch')
    return p
def check(seeds):
    ensure(len(seeds)==len(set(seeds))==2 and all(0<s<2**128 for s in seeds),'seed count/width')
    ensure([hashlib.sha256(str(t).encode()).hexdigest() for t in seeds]==(ROOT/'commit.sha256').read_text().splitlines(),'commitment')
    ensure(read(ROOT/'seal.json')==manifest(),'seal mismatch')
def exchange(proc,request):
    proc.stdin.write(json.dumps(request,allow_nan=False)+'\n');proc.stdin.flush()
    return json.loads(proc.stdout.readline())
def episode(task,batch,seed):
    x,pool,q=inputs(seed)
    y=simulate(task,x,4800)
    cache={};arms={};ps=programs()
    for arm in ARMS:
        opening=dict(arm=arm,program=ps[arm],x=x.tolist(),pool=pool.tolist(),y=y.tolist())
        with subprocess.Popen([sys.executable,'-I','-B',str(ROOT/'code/worker.py')],
              text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
            try:
                offer=exchange(proc,opening);indices=offer['indices']
                ensure(len(set(indices))==len(indices)==24 and all(type(k)==int and 0<=k<192 for k in indices),'selection')
                novel=[j for j in indices if j not in cache]
                if novel:cache.update(zip(novel,simulate(task,pool[novel],4800).tolist(),strict=True))
                bought=[cache[j]for j in indices]
                reply=exchange(proc,dict(bought=bought,q=q.tolist()))
                ensure(proc.wait(timeout=15)==0,'worker')
            finally:
                if proc.poll() is None:proc.kill()
        arms[arm]=dict(indices=indices,bought=bought,log=offer['log'],pred=reply['pred'],trace=reply['trace'],
                       seconds=offer['seconds']+reply['seconds'])
    return dict(task=task,batch=batch,x=x.tolist(),initial=y.tolist(),pool=pool.tolist(),q=q.tolist(),arms=arms,calls=len(cache)+24)
def open_blind(seeds):
    check(seeds);start=time.monotonic()
    folder=ROOT/'results'
    write(folder/'opened.json',dict(seeds=seeds,seal=sha(ROOT/'seal.json')))
    packets=[]
    for i,seed in enumerate(seeds,1):
        for task,child in zip(TEST,np.random.SeedSequence(seed).spawn(2),strict=True):
            p=episode(task,i,child)
            write(folder/f'pred-{i}-{task}.json',p);packets.append(p)
    lock=[digest(p)for p in packets]
    write(folder/'predictions.json',dict(lock=lock,seconds=time.monotonic()-start))
    truth=[target(p['task'],np.array(p['q'])).tolist()for p in packets]
    write(folder/'observations.json',dict(values=truth,lock=lock))
    report=score(packets,truth)
    check(seeds)
    write(folder/'verdict.json',dict(report,seconds=time.monotonic()-start,calls=sum(p['calls']+256 for p in packets)))
    print('passed cells',report['passed_cells'],'eligible',report['eligible'])
if __name__=='__main__':
    if sys.argv[1]=='seal':write(ROOT/'seal.json',manifest())
    elif sys.argv[1]=='open':open_blind(list(map(int,Path(sys.argv[2]).read_text().split())))
