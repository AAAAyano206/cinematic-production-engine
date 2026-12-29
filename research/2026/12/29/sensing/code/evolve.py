"""Search and edit a grammar of proposal generators with measured feedback."""
from lab import *
import policy as pol
from copy import deepcopy
import time

BASE=dict(route=[0,.1],pairs=[['duration','impulse'],['curve','energy']],
          emit=['a'],query='w',kernels=['smooth','rational'])
GEN=[['mix','ancestor','draw'],['cross','draw','sensor'],['edge','hard','draw']]

def dataset():
    with np.load(OUT/'dev.npz')as file:
        for task in DEV:
            for seed in (4101,4102,4103):
                x,p,q=inputs(seed)
                d={k:file[f'{task}_{seed}_{k}'] for k in (*GROUPS,'peak','y')}
                yield x,p,q,d,task,seed

def assess(program,sets):
    score=[];paid=[]
    for x,p,q,d,task,seed in sets:
        init={k:v[:24] for k,v in d.items()if k!='y'}
        pair=pol.choose(program,x,init['peak'][:,0])
        pair,i=pol.select(program,x,{k:init[k] for k in ['peak',*pair]},p,'full')
        ix=np.r_[np.arange(24),24+np.array(i)]
        acquired={k:d[k][ix]for k in ['peak',*pair]}
        result=pol.execute(program,np.vstack([x,p[i]]),acquired,pair,q,'full')
        score.append(stats(result['guard'],d['y']))
        paid.append(dict(pair=pair,buy=i,gate=result['gate']))
    return np.array(score),paid

def sample(rng,seq):return seq[int(rng.integers(len(seq)))]

def compile_rule(rule,rng,ancestor,hard):
    if isinstance(rule,list):
        return [rule[0],*[compile_rule(t,rng,ancestor,hard)for t in rule[1:]]]
    if rule=='ancestor':return deepcopy(ancestor)
    if rule=='hard':return hard
    if rule=='sensor':return sample(rng,'ab')
    return sample(rng,'abuvwr d'.replace(' ',''))

def rewrite(generator,pool,topic):
    # Learn which meta-instructions to graft from program ancestry.
    rank=sorted(pool,key=lambda a:(a['score'][topic[0]][topic[1]][0],a['loss']))
    a,b=rank[:2]
    op='edge' if topic[1]>=2 else 'mix'
    subtree=[op,a['production'],b['production']]
    # Keep syntax bounded on long runs, never eval arbitrary source.
    return [a['production'],subtree if len(str(subtree))<260 else
            [op,'sensor','hard'],['cross' if a['cut'] else 'bend','ancestor',b['production'][-1]]]

def propose(rng,parent,editor,hard,profiles,history,i,cut):
    p=deepcopy(parent)
    production=editor[i%len(editor)]
    stem=sample(rng,'uvw') if cut else sample(rng,p['emit'])
    tree=compile_rule(production,rng,stem,hard)
    p['emit']=[tree] if cut or i%2 else [stem,tree]
    p['query']=compile_rule(sample(rng,editor),rng,sample(rng,'uvw') if cut else p['query'],hard)
    p['kernels']=sample(rng,[['smooth'],['rational'],['matern','rational'],['smooth','rational']])
    split=int(rng.integers(3))
    p['route']=[split,float(np.quantile(profiles[:,split],sample(rng,[.25,.5,.75])))]
    # Every generation contains a complete sweep of the six raw groups.
    for side in range(2):
        order=list(GROUPS)
        a=order[(i+side*3)%6]
        if history and i>=6:
            a=sample(rng,history)['program']['pairs'][side][0]
        b=sample(rng,[k for k in order if k!=a])
        p['pairs'][side]=[a,b]
    return p,production

def run():
    start=time.monotonic()
    data=list(dataset())
    prof=np.array([pol.profile(x,d['peak'][:24,0]) for x,_,_,d,_,_ in data])
    cache={}
    def evaluate(p):
        key=digest(p)
        if key not in cache:cache[key]=assess(p,data)
        return cache[key]
    base,_=evaluate(BASE)
    scale=np.array([np.ptp(d['peak'][:24]) for _,_,_,d,_,_ in data])[:,None]
    def step(parent,editor,hist,g,mode):
        rng=np.random.default_rng(27100+g)
        previous,_=evaluate(parent)
        idx,cell=map(int,np.unravel_index(np.argmax(previous[:,:,0]/scale),scale.shape[:1]+(4,)))
        x,_,_,d,task,seed=data[idx]
        res=abs(pol.baselines.predict(x,d['peak'][:24,0],x)-d['peak'][:24,0])
        hard='uvw'[int(np.argmax(abs(pol.standard(x).T@res)))]
        candidates=[]
        for i in range(12):
            cut=mode in ('cut','restart')
            program,rule=propose(rng,parent,editor,hard,prof,hist,i,cut)
            score,paid=evaluate(program)
            loss=float((score[:,:,0]/scale).mean()+.2*(score[:,:,2]/scale).max())
            ok=passed(score,previous)
            candidates.append(dict(program=program,production=rule,cut=cut,loss=loss,
                score=score.tolist(),paid=paid,passes=int(ok.sum()),accepted=bool(ok.all())))
        win=min(range(12),key=lambda i:(-candidates[i]['passes'],candidates[i]['loss']))
        best=candidates[win]
        new=rewrite(editor,candidates,(idx,cell))
        return dict(g=g,mode=mode,parent=parent,topic=[task,seed,cell,hard],editor=editor,
                    rewritten=new,candidates=candidates,selected=win,accepted=best['accepted']),best
    history=[];editor=GEN;parent=BASE;stalls=0
    records=[];accepted=[];controls={};nominated=[]
    for g in range(1,7):
        row,best=step(parent,editor,history,g,'full')
        records.append(row)
        nominated.append(best['program'])
        if row['accepted']:
            parent=best['program'];accepted.append(parent);stalls=0
        else:stalls+=1
        history.append(best)
        editor=row['rewritten']
        print(g,row['topic'],best['passes'],best['loss'],len(cache),flush=True)
        if stalls>=2 or len(accepted)>=2:break
    diagnostic=len(accepted)<2
    chosen=nominated[:2] if diagnostic else accepted[:2]
    # Replay the very same final proposal round with one edit mechanism removed.
    g=2 if diagnostic else len(records)
    source=records[g-1]
    for mode in ['cut','frozen','restart','forget']:
        fresh=mode=='restart'
        row,best=step(BASE if fresh else source['parent'],GEN if mode in ('frozen','restart')
                      else source['editor'],[] if mode in ('restart','forget') else history[:g-1],g,mode)
        records.append(row)
        controls[mode]=best['program']
    banks=dict(start=BASE,first=chosen[0],second=chosen[1],**controls)
    write(OUT/'development.json',dict(start=base.tolist(),records=records,methods=banks,
          diagnostic=diagnostic,accepted=len(accepted),unique=len(cache),seconds=time.monotonic()-start))
if __name__=='__main__':run()
