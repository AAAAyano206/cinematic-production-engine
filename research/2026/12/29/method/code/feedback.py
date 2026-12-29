"""Real feedback on development only. Never access held batches or change the gate."""
import sys,time
import numpy as np
from guard import read,root,put,policyfit,predict,m
import oracle
def score(f,rows):
    y=predict(f,rows)
    mm=np.array([oracle.sample(*t['public'][:2],x,4800) for x,t in zip(y,rows)])
    e=abs(mm-[t['public'][4] for t in rows])
    return dict(mean=float(e.mean()),worst=float(e.max()),hits=int(sum(e<=1)),measured=mm.tolist(),proposal=y.tolist())
def main():
    start=time.monotonic();r=root/'work-3'
    rows=read(root/'dev.json')['rows']
    parent=read(root/'work-2/pilot.json')['arms']['m1']
    history=read(r/'repair.json')['trace']
    log={}
    for name in ('m2','cut'):
        base=read(r/(name+'.json'))
        fit,_=policyfit(base,rows[:128])
        trials=history[name]['results'][history[name]['winner']]
        order=sorted(trials,key=lambda t:t['risk'])
        # Tail-first recovery: no reuse of numerically equivalent training proposals.
        seen=[];attempts=[]
        for rec in order:
            fit['rule']=rec['rule']
            y=predict(fit,rows[384:])
            if any(np.allclose(y,v,rtol=0,atol=1e-10) for v in seen):continue
            seen.append(y)
            check=score(fit,rows[384:])
            good=(check['worst']<=parent['worst'] and check['hits']>=parent['hits'] and check['mean']<=.98*parent['mean'])
            attempts.append(dict(rule=rec['rule'],check=check,passed=good))
            print(name,rec['rule'],check['mean'],check['worst'],good,flush=True)
            if len(attempts)==6:break
        # Both arms receive the same trials, judge with the same loss and constraints.
        pool=[i for i,a in enumerate(attempts) if a['passed']]
        i=min(pool or range(len(attempts)),key=lambda k:attempts[k]['check']['mean'])
        log[name]=dict(attempts=attempts,winner=i,accepted=bool(pool))
        put(r/('final-'+name+'.json'),dict(body=base['body'],rule=attempts[i]['rule']))
    put(r/'feedback.json',dict(arms=log,seconds=time.monotonic()-start))
if __name__=='__main__':main()
