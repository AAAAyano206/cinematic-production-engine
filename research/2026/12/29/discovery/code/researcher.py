"""Offline method search. The unit of inheritance is a generator, never trained weights."""
from design import *
from language import select,fit,normalize
import time,sys
from functools import lru_cache
BASE=dict(code=[],ask=['spread'],kind='matern')
OPS=('square','inv','root','bend','mul','diff')
LINKS=('focus','stretch','trend','embed')
ASK=('spread','material','force','variance','disagreement')
KINDS=('matern','smooth','rational')
def choose(rng,x):return x[int(rng.integers(len(x)))]
def draw(rng):
    return dict(op=choose(rng,OPS),criterion=choose(rng,['residual','output']),link=choose(rng,LINKS))
def sample(p,x,y,pool,take,passive=False):
    idx,log=select(p,x,y,pool,24)
    if passive:idx=list(range(24))
    v=take(idx)
    return np.vstack([x,pool[idx]]),np.r_[y,v],dict(bought=idx,initial=log)
@lru_cache(None)
def bench(code):
    p=json.loads(code);records=[]
    for row in read(ROOT/'results/source.json')['rows']:
        x,pool,q=inputs(row['seed'])
        X,Y,log=sample(p,x,np.array(row['initial']),pool,lambda idx:np.array(row['pool'])[idx])
        pred,_,_,tr=fit(p,X,Y,q)
        loss=np.tile(pred.reshape(2,64)[:,None,:],(1,2,1)).reshape(4,64)-row['test']
        scale=np.ptp(row['initial'])
        records.append((loss/scale,log['bought'],tr['blocks']))
    e=np.stack([v[0]for v in records]).reshape(4,2,4,64)
    risks=np.mean(abs(e),axis=(0,3))
    tail=np.quantile(abs(e),.95,axis=(0,3))
    report=dict(mean=risks.tolist(),tail=tail.tolist(),peak=float(abs(e).max()),
        score=float(np.mean(np.log(1e-12+risks))+.33*np.log(risks.max())+.12*np.log(abs(e).max())),
        selections=[r[1]for r in records],emissions=[r[2]for r in records])
    return report,e
def evaluate(p):return bench(json.dumps(p,sort_keys=True))
def problem(e,mode,turn):
    # Identify the weakest task/cell, then the variable whose error needs study.
    risks=abs(e).mean(axis=(0,3))+.1*np.quantile(abs(e),.95,axis=(0,3))
    i,j=map(int,np.unravel_index(risks.argmax(),risks.shape))
    if mode=='fixed-topic':i,j=turn%2,0
    rows=read(ROOT/'results/source.json')['rows'][i::2]
    x=np.vstack([inputs(t['seed'])[2].reshape(2,64,3)[j//2] for t in rows])
    X=normalize(x);r=e[:,i,j,:].ravel()
    evidence=[]
    for k in range(3):
        z=X[:,k]
        for name,v in [('signed',z),('edge',z*z),('hinge',np.maximum(z,0)),('interaction',z*X[:,(k+1)%3])]:
            corr=abs(float((v-v.mean())@r))/(np.linalg.norm(v-v.mean())*np.linalg.norm(r)+1e-12)
            evidence.append((float(corr),k,name))
    return dict(task=DEV[i],cell=CELLS[j],risk=risks.tolist(),evidence=sorted(evidence,reverse=True)[:4])
def synthesize(agenda,past):
    # Learn a conditional rewrite program from paired returns. Rules may compose.
    editor=[]
    for _,axis,kind in agenda['evidence']:
        field='force' if axis==2 else 'material'
        op={'edge':'square','hinge':'bend','interaction':'mul','signed':'inv'}[kind]
        editor.append(['insert',op,field])
    if past:
        # Transfer useful subtrees, including actions that failed the joint gate
        # but fixed a specific failure. A shared, independent scorer remains fixed.
        j=CELLS.index(agenda['cell']);i=DEV.index(agenda['task'])
        def risk(t):return t['metrics']['mean'][i][j]+.25*t['metrics']['tail'][i][j]
        for row in sorted(past,key=risk)[:4]:
            t=row['program']
            editor.append(['reuse',t['code'][-1],t['ask'][-1],t['kind']])
            if len(t['code'])>=2:editor.append(['splice',t['code'][-2:]])
    return editor
def edit(parent,editor,turn,mode):
    rng=np.random.default_rng(170311+turn)
    # Pre-draw in every arm to isolate the interventions.
    out=[];depth=len(parent['code'])
    for j in range(12):
        fresh=[draw(rng)for _ in range(depth)]
        a=draw(rng);query=choose(rng,ASK);typ=choose(rng,KINDS)
        index=int(rng.integers(len(editor)))
        instr=editor[index]
        body=parent['code'][:]
        if mode in ('cut','restart'):body=fresh
        if mode in ('restart','frozen'):instr=['random']
        if j<10:
            if instr[0]=='insert':
                if j%2==0:a['op']=instr[1]
                query=instr[2]
            if instr[0]=='reuse':
                b=instr[1];a=dict(b,op=a['op']) if j%2 else dict(a,link=b['link'])
                query,typ=instr[2:]
            if instr[0]=='splice' and body:
                body[-1]=instr[1][0];a=instr[1][1]
        body.append(a)
        out.append(dict(code=body,ask=[choose(rng,('spread','variance','disagreement')),query],kind=typ))
    return out
def track(mode):
    history=[];parent=BASE;miss=0;past=[]
    for turn in range(6):
        metrics,e=evaluate(parent)
        agenda=problem(e,mode,turn)
        editor=synthesize(agenda,[] if mode=='no-memory' else past)
        if mode=='no-memory':
            # Matched editor length and random index stream. Discard copied subtrees.
            size=len(synthesize(agenda,past));editor=(editor*size)[:size]
        programs=edit(parent,editor,turn,mode)
        rows=[dict(program=p,metrics=evaluate(p)[0])for p in programs]
        def allowed(t):
            a=t['metrics']
            return (a['score']<metrics['score']-.02 and
                np.all(np.mean(a['mean'],axis=1)<=np.mean(metrics['mean'],axis=1))
                and a['peak']<=metrics['peak'])
        eligible=[i for i,t in enumerate(rows) if allowed(t)]
        best=min(eligible or range(12),key=lambda i:rows[i]['metrics']['score'])
        before=parent
        if eligible:parent=rows[best]['program'];miss=0
        else:miss+=1
        history.append(dict(turn=turn,parent=before,old=metrics,question=agenda,editor=editor,
                     candidates=rows,eligible=eligible,selected=best,accepted=bool(eligible),next=parent))
        past.extend(rows)
        if miss>=2:break
    return history
def proposal(h):return h['candidates'][h['selected']]['program']
def run():
    modes=('live','cut','restart','frozen','fixed-topic','no-memory')
    return {m:track(m)for m in modes}
if __name__=='__main__':
    start=time.monotonic();db=run()
    for m,h in db.items():print(m,[(t['question']['task'],t['question']['cell'],t['accepted'],round(t['candidates'][t['selected']]['metrics']['score'],3))for t in h])
    write(ROOT/'results/search.json',dict(branches=db,seconds=time.monotonic()-start,distinct=bench.cache_info().misses))
