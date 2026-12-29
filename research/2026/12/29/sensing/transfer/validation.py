from archive import *
import subprocess as sp
import json,hashlib
from intervals import paired

def seal():
    originals=read(ROOT/'seal.json')
    for f,h in originals.items():ensure(sha(ROOT.parent/f)==h,'old file changed')
    files=[*sorted(here.glob('*.py')),ROOT/'seal.json',
           *(here/f for f in ('plan.md','protocol.md','physics.md','commit.sha256','archive.npz','research.json','blank.json'))]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}

def batches(seeds):
    ensure(len(set(seeds))==len(seeds)==2 and all(0<n<2**128 for n in seeds),'roots')
    ensure([hashlib.sha256(str(n).encode()).hexdigest()for n in seeds]==
           (here/'commit.sha256').read_text().split(),'commitment')
    for n in seeds:yield from zip(['crashbox','hydraulic'],np.random.SeedSequence(n).spawn(2))

def sample(t,x,hz):
    from novel import trace
    a=trace(t,x,hz)
    f=a['force']
    ensure((f>=0).all() and (a['energy']>=0).all() and np.isfinite(a['nodes']).all(),'physics')
    ensure(a['nodes'].shape[1]==f.shape[1]+1 and np.allclose(f.sum(1)/hz,a['impulse'])
           and np.allclose((f>0).sum(1)/hz,a['duration']),'time')
    return a

def execute(t,seed,methods):
    x,pool,q=inputs(seed)
    initial=features(sample(t,x,4800))
    cache={};rows={}
    def send(**kwargs):
        proc.stdin.write(json.dumps(kwargs,allow_nan=False,default=lambda v:v.tolist())+'\n')
        proc.stdin.flush()
    def receive():return json.loads(proc.stdout.readline())
    for n in [*methods,'fixed','classic','local','raw','ask-only','fit-only','forced-ask','forced-fit']:
        with sp.Popen([sys.executable,'-B',str(here/'executor.py')],stdin=sp.PIPE,stdout=sp.PIPE,text=True)as proc:
            send(x=x,pool=pool,y=initial['peak'][:,0],method=methods.get(n,methods['second']),name=n)
            pair=receive()['pair']
            ensure(len(pair)==len(set(pair))<=2 and set(pair)<=set(GROUPS),'sensor budget')
            send(**{k:initial[k]for k in pair})
            design=receive()
            idx=design['buy']
            ensure(len(set(idx))==len(idx)==24 and all(type(i)==int and 0<=i<192 for i in idx),'sample budget')
            miss=sorted(set(idx)-cache.keys())
            if miss:
                result=features(sample(t,pool[miss],4800))
                for j,i in enumerate(miss):cache[i]={k:v[j] for k,v in result.items()}
            send(data={k:np.stack([cache[i][k] for i in idx])for k in ['peak',*pair]},q=q)
            answer=receive()
            ensure(proc.wait(timeout=15)==0 and len(answer['prediction'])==128 and
                   np.isfinite(answer['prediction']).all(),'prediction')
            rows[n]=dict(pair=pair,**design,**answer)
    ensure(rows['second']['buy']==rows['ask-only']['buy'],'wrong shadow')
    return dict(task=t,unique=len(cache)+24,rows=rows)

def predict(seeds):
    methods={n:r['method'] for n,r in read(here/'research.json')['records'][-1].items()}
    methods['blank']=read(here/'blank.json')['method']
    return [execute(t,s,methods)for t,s in batches(seeds)]

def reveal(seeds,save):
    answers=[]
    for i,(t,s) in enumerate(batches(seeds)):
        x,pool,q=inputs(s)
        y=[]
        for hz in (4800,9600):
            a=sample(t,q,hz)
            y.append(a['peak'].reshape(2,64))
            if save and i<2:
                with (here/f'{t}-{hz}.npz').open('xb')as f:
                    np.savez_compressed(f,x=x[:3],hz=hz,**sample(t,x[:3],hz))
        answers.append(np.stack(y).transpose(1,0,2).reshape(4,64).tolist())
    return answers

def score(cases,y):
    tables={};errors={}
    for n in cases[0]['rows']:
        pred=np.array([a['rows'][n]['prediction']for a in cases])
        s=np.stack([stats(p,t) for p,t in zip(pred,y)])
        tables[n]=dict(by_task=s.reshape(2,2,4,4)[...,0].mean((0,2)).tolist(),
                    cells=s.tolist(),actions=[[a['rows'][n][j]for j in ('a','f')] for a in cases])
        errors[n]=abs(pred.reshape(4,2,64).repeat(2,axis=1)-np.array(y)).reshape(2,2,4,64)
    def val(n):return np.array(tables[n]['cells'])
    first=passed(val('first'),val('local'))
    second=passed(val('second'),val('first'))
    ok=first&second
    controls={}
    for n in tables:
        if n in ('first','second'):continue
        gain=errors[n]-errors['second']
        good=(val('second')[:,:,0]<=.98*val(n)[:,:,0])&(val('second')[:,:,0]<val(n)[:,:,0])
        ok&=good
        controls[n]=dict(win=int(good.sum()),worse=int((gain.mean(-1)<0).sum()),
                         ties=int((gain.mean(-1)==0).sum()),ci=paired(gain,81351))
    return dict(tables=tables,controls=controls,first=int(first.sum()),second=int(second.sum()),
                eligible=int(ok.sum()))

def run(stage):
    start=time.monotonic()
    if stage=='seal':return write(here/'seal.json',seal())
    ensure(read(here/'seal.json')==seal(),'manifest')
    p=here/'predictions.json'
    if stage=='predict':
        seeds=list(map(int,sys.stdin.read().split()))
        cases=predict(seeds)
        write(p,dict(seeds=seeds,cases=cases,seconds=time.monotonic()-start))
        return write(here/'lock.json',dict(sha256=sha(p),seal=sha(here/'seal.json')))
    ensure(read(here/'lock.json')==dict(sha256=sha(p),seal=sha(here/'seal.json')),'predictions')
    data=read(p)
    if stage=='reveal':
        y=reveal(data['seeds'],True)
        write(here/'truth.json',dict(y=y,lock=sha(p)))
        return write(here/'scores.json',dict(**score(data['cases'],y),seconds=time.monotonic()-start))
    ensure(stage=='replay','unknown stage')
    ensure(data['cases']==predict(data['seeds']),'predictions')
    ensure(read(here/'truth.json')['y']==reveal(data['seeds'],False),'replay')
    print('exact',time.monotonic()-start)
if __name__=='__main__':run(sys.argv[1])
