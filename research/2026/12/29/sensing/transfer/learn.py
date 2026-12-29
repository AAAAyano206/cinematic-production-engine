"""Learn two conditional decisions from paired interventions on entire task families."""
from archive import *
import policy as pol
from copy import deepcopy
from functools import lru_cache

def load():
    records=[]
    with np.load(here/'archive.npz')as file:
        for t in DEV+TEST:
            for n in range(6101,6107):
                d={k:file[f'{t}_{n}_{k}']for k in (*GROUPS,'peak','y')}
                records.append((*inputs(n),d))
    return records

def interpret(rule,state):
    if type(rule)==int:return rule
    j,cut,l,r=rule
    return interpret(l if state[j]<=cut else r,state)

def tree(X,slope,depth=2):
    # Gains are relative to keeping the local stage. Penalize false positives.
    value=np.minimum(slope,.5)+np.minimum(slope,0)
    def fit(rows,level):
        best=max(0.,value[rows].sum())
        pick=int(best>0.)
        if not level:return best,pick
        for j in range(X.shape[1]):
            ids=rows[np.argsort(X[rows,j])]
            v=np.cumsum(value[ids])
            gains=np.maximum(v,0)+np.maximum(v[-1]-v,0)
            for i in range(4,len(ids)-3):
                if gains[i-1]<=best+.04:continue
                a,b=X[ids[i-1],j],X[ids[i],j]
                if a>=b:continue
                lv,left=fit(ids[:i],level-1)
                rv,right=fit(ids[i:],level-1)
                if lv+rv>best+.04:
                    best=lv+rv
                    pick=[j,float(.5*(a+b)),left,right]
        return best,pick
    return fit(np.arange(len(slope)),depth)[1]

def signature(x,y,s):
    return np.r_[pol.profile(x,y),[np.max(abs(pol.standard(c).T@pol.standard(y)))/len(x)
                                    for c in s]]

def route(p,x,d):
    y=d['peak'][:,0]
    pair=pol.choose(p,x,y)
    return pair,[d[k] for k in pair]

def draw(p,x,d,pool):
    pair,s=route(p,x,d)
    y=d['peak'][:,0]
    return pair,signature(x,y,s),pol.acquire(p,x,y,s,pool)

def fit(p,x,d,q,pair):
    y=d['peak'][:,0]
    s=[d[k] for k in pair]
    return (signature(x,y,s),pol.estimate(None,x,y,None,q),pol.estimate(p,x,y,s,q))

def cost(stat):
    return stat[...,0].mean(-1)+.2*stat[...,2].max(-1)

def learn(p,train):
    ans=np.array([test(digest(p),int(i)) for i in train],dtype=object)
    first=np.vstack(ans[:,0]);second=np.stack(ans[:,1]);sc=np.stack(ans[:,2])
    score=cost(sc)
    # Compare acquisition conditional on local fit. Fit decisions use BOTH tables.
    ar=tree(first,1-score[:,1,0]/(score[:,0,0]+1e-10))
    fr=tree(second.reshape(-1,5),(1-score[:,:,1]/(score[:,:,0]+1e-10)).ravel())
    return dict(program=p,ask=ar,fit=fr)

library={}
@lru_cache(None)
def test(key,i):
    p=library[key]
    x,pool,q,d=DATA[i]
    initial={k:v[:24]for k,v in d.items()if k!='y'}
    pair,profile,idx=draw(p,x,initial,pool)
    features=[];choices=[]
    for buy in (list(range(24)),idx):
        ix=np.r_[np.arange(24),24+np.array(buy)]
        visible={k:d[k][ix] for k in ['peak',*pair]}
        feat,a,b=fit(p,np.vstack([x,pool[buy]]),visible,q,pair)
        features.append(feat)
        choices.append([stats(a,d['y']),stats(b,d['y'])])
    return profile,np.stack(features),np.stack(choices)

def evaluate(rule,indices):
    p=rule['program'];key=digest(p)
    out=[];log=[]
    for i in indices:
        state,next_state,scores=test(key,int(i))
        a=interpret(rule['ask'],state)
        f=interpret(rule['fit'],next_state[a])
        out.append(scores[a,f])
        log.append([a,f])
    return np.array(out),log

def emit(rule,parents,rng,cut):
    # Grammar terminal is an entire query / embedding instruction from the archive.
    def expand(expr):
        if isinstance(expr,list):return [expr[0],expand(expr[1]),expand(expr[2])]
        if expr in ('sense','axis') or cut:return str(rng.choice(list('ab'if expr=='sense' else 'uvwr')))
        return deepcopy(parents[expr[0]]['query' if expr[1]=='q'else 'emit']) if expr[1]=='q' else deepcopy(parents[expr[0]]['emit'][0])
    return expand(rule)

def generate(rules,parents,g,mode):
    # Identical deterministic draws per proposal slot, independent of other slots.
    for j in range(12):
        rng=np.random.default_rng(7000+g*100+j)
        i=int(rng.integers(len(parents)))
        p=deepcopy(parents[i])
        a,b=list(rng.choice(GROUPS,2,replace=False))
        p['pairs'][j%2]=[str(a),str(b)]
        k=j%len(rules)
        q,f=rules[k]
        p['query']=['mix',emit(q,parents,rng,mode=='cut'),'b']
        p['emit']=[['mix','a',emit(f,parents,rng,mode=='cut')],['cross','b','w']]
        yield p,k

def rewrite(grammar,results):
    # Synthesize new proposal code from different winners of the two interventions.
    i=int(np.argmin([v['stage'][0] for v in results]))
    j=int(np.argmin([v['stage'][1] for v in results]))
    a=grammar[results[i]['production']][0]
    b=grammar[results[j]['production']][1]
    if len(str(a))+len(str(b))>170:a,b=(0,'q'),(1,'f')
    return [[['mix',a,'sense'],['edge',b,'axis']],
            [['cross',a,(1,'q')],['mix',b,(0,'f')]],
            [['edge',b,a],['cross',a,'sense']]], [results[i]['method']['program'],results[j]['method']['program']]

def search(excluded):
    train=[i for i in range(30) if i//6!=excluded]
    valid=[i for i in range(30)if i//6==excluded] or train
    base=read(OUT/'active.json')['methods']
    initial=[base[k]for k in ['first','second']]
    grammar=[[(0,'q'),(1,'f')],[['mix','sense','axis'],(0,'f')],[(1,'q'),['edge','axis','sense']]]
    methods={}
    for name in ('first','second','cut','frozen','restart'):
        start=name in ('first','restart')
        gen=grammar if start or name=='frozen'else new
        parents=initial if start else edited
        scores=[]
        for p,k in generate(gen,parents,int(name!='first'),name):
            key=digest(p)
            library[key]=p
            m=learn(p,train)
            sc,dec=evaluate(m,train)
            full=np.stack([test(key,i)[2]for i in train])
            c=cost(full)
            ratio=cost(sc)/(c[:,0,0]+1e-10)
            stage=(c[:,1,0]/(c[:,0,0]+1e-10),c[:,0,1]/(c[:,0,0]+1e-10))
            scores.append(dict(method=m,production=k,stage=[float(v.mean())for v in stage],
                         loss=float(ratio.mean()+.35*ratio.max()),decisions=dec))
        j=int(np.argmin([v['loss']for v in scores]))
        if name=='first':new,edited=rewrite(gen,scores)
        m=scores[j]['method']
        score,dec=evaluate(m,valid)
        local,_=evaluate(dict(m,ask=0,fit=0),valid)
        methods[name]=dict(proposals=scores,editor=gen,winner=j,method=m,
                           holdout=score.tolist(),local=local.tolist(),actions=dec)
    return methods

if __name__=='__main__':
    start=time.monotonic()
    DATA=load()
    folds=[]
    for k in range(6):
        folds.append(search(k))
        print('fold',k,'programs',len(library),'replays',test.cache_info().misses,flush=True)
    control=np.vstack([np.array(f['first']['local'])for f in folds[:5]])
    checks={}
    for n in folds[-1]:
        a=np.vstack([np.array(f[n]['holdout'])for f in folds[:5]])
        good=passed(a,control)
        checks[n]=int(good.sum())
        if n in ('first','second') and good.all():control=a
    write(here/'research.json',dict(records=folds,checks=checks,seconds=time.monotonic()-start,
            unique=len(library),interventions=test.cache_info().misses))
    print(checks)
