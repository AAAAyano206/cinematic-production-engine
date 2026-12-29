"""Second, separately registered interpreter. Two live sensor arguments."""
from lab import *
import evolve as evo
import policy as pol

old_propose=evo.propose
old_assess=evo.assess

def typed(rng,parent,editor,hard,profiles,history,i,cut):
    p,rule=old_propose(rng,parent,editor,hard,profiles,history,i,cut)
    left,right=('a','b') if i%2 else ('b','a')
    tree=p['emit'][-1]
    # Keep sensor arguments outside the mutable subtree, even after a cut.
    p['emit']=[['mix',left,tree],['mix',right,['cross','w',left]]]
    p['query']=['mix',p['query'],['edge',left,['mix',right,hard]]]
    return p,rule

def verify(program,sets):
    score,paid=old_assess(program,sets)
    for record,(x,p,q,d,task,seed) in zip(paid,sets):
        pair=record['pair']
        idx=record['buy']
        xx=np.vstack([x,p[idx]])
        ix=np.r_[np.arange(24),24+np.array(idx)]
        y=d['peak'][ix,0]
        s=[d[k][ix] for k in pair]
        baseline=pol.estimate(program,xx,y,s,q)
        effects=[]
        for j in (0,1):
            alt=s.copy()
            alt[j]=np.roll(s[j][:24],7,axis=0)
            buy=pol.acquire(program,x,y[:24],[a[:24] for a in alt],p)
            alt[j]=np.roll(s[j],7,axis=0)
            other=pol.estimate(program,xx,y,alt,q)
            effects.append([len(set(idx)-set(buy)),float(abs(other-baseline).max())])
        record['intervention']=effects
    return score,paid

def save(path,obj):
    ensure(path.name=='development.json','unexpected output')
    write(OUT/'active.json',obj)

if __name__=='__main__':
    evo.propose=typed
    evo.assess=verify
    evo.write=save
    evo.run()
