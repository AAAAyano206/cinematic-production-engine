from pathlib import Path
import sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'transfer'))
import validation as v
from archive import *
import subprocess as sp,json,hashlib
import novel
from intervals import paired

rigs=(*DEV,*TEST,'crashbox','hydraulic')
def manifest():
    ensure(v.seal()==read(here/'seal.json'),'previous seal')
    files=[here/'seal.json',base/'plan.md',base/'commit.sha256',base/'run.py',base/'researcher.py',base/'protocol.md']
    return {str(p.relative_to(ROOT)):sha(p)for p in files}

def cases(seeds):
    ensure(len(set(seeds))==len(seeds)==2 and [hashlib.sha256(str(a).encode()).hexdigest()for a in seeds]
         ==(base/'commit.sha256').read_text().split(),'seed')
    for a in seeds:yield from zip(rigs,np.random.SeedSequence(a).spawn(len(rigs)))

def simulate(t,x,hz):
    return measure(t,x,hz) if t in DEV+TEST else novel.trace(t,x,hz)

def predict(seeds):
    methods={n:r['method'] for n,r in read(here/'research.json')['records'][-1].items()}
    methods['old-blank']=read(here/'blank.json')['method']
    model=methods.pop('second')
    controls={'second':model,**{'old-'+k if k!='old-blank'else k:m for k,m in methods.items()}}
    v.sample=simulate
    out=[]
    for t,s in cases(seeds):
        c=v.execute(t,s,controls)
        x,pool,q=inputs(s)
        shadow=c['rows']['second']
        idx=shadow['buy'];pair=shadow['pair']
        xx=np.vstack([x,pool[idx]])
        # Repeated integration is an integrity check of exactly the same support.
        data=features(simulate(t,xx,4800))
        msg=dict(x=xx,q=q,p=model['program'],pair=pair,data={k:data[k]for k in ['peak',*pair]})
        output=sp.check_output([sys.executable,'-B',str(base/'researcher.py')],
            input=json.dumps(msg,allow_nan=False,default=lambda a:a.tolist()),text=True)
        result=json.loads(output)
        pred=result['predictions']
        for k,a in c['rows'].items():pred['binary'if k=='second'else k]=a['prediction']
        ensure(np.allclose(pred['shadow'],pred['ask-only'],atol=1e-9,rtol=0),'not paired')
        ensure(all(len(a)==128 and np.isfinite(a).all()for a in pred.values()),'invalid')
        out.append(dict(task=t,unique=c['unique'],pair=pair,points=idx,
                        controls={k:[a['pair'],a['buy']]for k,a in c['rows'].items()},**result))
    return out

def solve(seeds):
    y=[]
    for t,s in cases(seeds):
        q=inputs(s)[2]
        a=[simulate(t,q,hz)['peak'].reshape(2,64) for hz in (4800,9600)]
        y.append(np.stack(a).transpose(1,0,2).reshape(4,64).tolist())
    return y

def judge(data,y):
    tables={};errors={};controls={}
    for k in data[0]['predictions']:
        x=np.array([row['predictions'][k]for row in data])
        errors[k]=abs(x.reshape(14,2,64).repeat(2,axis=1)-np.array(y)).reshape(2,7,4,64)
        tables[k]=np.stack([stats(a,b)for a,b in zip(x,y)])
    first=passed(tables['first'],tables['anchor'])
    second=passed(tables['second'],tables['first'])
    ok=first&second
    for k,a in tables.items():
        if k in ('first','second'):continue
        u,w=tables['second'][:,:,0],a[:,:,0]
        better=(u<w)&(u<=.98*w)
        ok&=better
        controls[k]=dict(gain=int(better.sum()),harm=int((u>w).sum()),ties=int((u==w).sum()),
          tail=(tables['second']>a).sum((0,1)).tolist())
    # Paired block bootstraps on all seven systems in parallel. Same draws, Bonferroni over systems.
    names=list(controls)
    diff=np.stack([(errors[k]-errors['second']).mean(2)for k in names])
    rng=np.random.default_rng(81351)
    weights=np.empty((2,200000,64),dtype=np.uint8)
    for i in range(0,200000,1000):
        for side in range(2):
            idx=rng.integers(64,size=(1000,64))
            weights[side,i:i+1000]=np.bincount((idx+64*np.arange(1000)[:,None]).ravel(),
                                               minlength=64000).reshape(1000,64)
    for j,k in enumerate(names):
        draws=np.empty((2,200000,len(rigs)))
        for i in range(0,200000,5000):
            a,b=weights[:,i:i+5000].astype(float)/64
            left=a@diff[j,0].T
            for side,right in enumerate((b,a)):
                draws[side,i:i+5000]=(left+right@diff[j,1].T)/2
        z=np.quantile(draws,[.001/14,1-.001/14],axis=1)
        controls[k]['ci']=np.column_stack([z[0].min(0),z[1].max(0)]).tolist()
    return dict(tables={k:a.tolist()for k,a in tables.items()},controls=controls,
                first=int(first.sum()),second=int(second.sum()),eligible=int(ok.sum()),rigs=rigs)

def main(stage):
    start=time.monotonic()
    if stage=='seal':return write(base/'seal.json',manifest())
    ensure(manifest()==read(base/'seal.json'),'sealed')
    p=base/'predictions.json'
    if stage=='predict':
        roots=list(map(int,sys.stdin.read().split()))
        out=predict(roots)
        write(p,dict(seeds=roots,cases=out,seconds=time.monotonic()-start))
        return write(base/'lock.json',dict(sha256=sha(p),seal=sha(base/'seal.json')))
    ensure(read(base/'lock.json')==dict(sha256=sha(p),seal=sha(base/'seal.json')),'lock')
    obj=read(p)
    if stage=='replay':
        ensure(predict(obj['seeds'])==obj['cases'],'pred')
        ensure(solve(obj['seeds'])==read(base/'truth.json')['y'],'y')
        print('exact',time.monotonic()-start)
        return
    ensure(stage=='reveal','unknown')
    y=solve(obj['seeds'])
    write(base/'truth.json',dict(y=y,lock=sha(p)))
    write(base/'scores.json',dict(**judge(obj['cases'],y),seconds=time.monotonic()-start))
if __name__=='__main__':main(sys.argv[1])
