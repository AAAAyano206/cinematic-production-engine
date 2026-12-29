"""Synthesize a routing policy after a physical tail failure. Training only."""
from pathlib import Path
import json,sys,time
import numpy as np
import method as m
from data import put,root
def read(p):return json.loads(p.read_text())

def policyfit(program,tr):
    seed=program['body']
    first,log1=m.fit(seed[:1],tr)
    final,log2=m.fit(seed,tr)
    # Reliability learned on fitted design, before observing a new task.
    out=dict(first=first,final=final,rule=program['rule'])
    risk=signals(out,tr)
    out['scale']={k:[float(np.quantile(v,z)) for z in (.5,.75,.90,.97,.99)] for k,v in risk.items()}
    return out,[log1,log2]

def signals(f,te):
    c=f['final']
    p,x,_=m.inputs(te)
    Z=m.start(x,c['axes'])
    for a,op,k,how in c['actions']:
        Z=m.extend(Z,m.block(x,a,op,k),how)
    Z=Z*(p*(1-p))[:,None]
    if 'cov' not in f:
        f['cov']=np.linalg.inv(Z.T@Z+np.eye(Z.shape[1])*1.e-5).tolist()
    lev=np.sqrt(np.maximum(np.sum((Z@np.array(f['cov']))*Z,axis=1),0))
    delta=abs(m.predict(c,te)-m.predict(f['first'],te))
    return dict(leverage=lev,correction=delta,joint=lev*delta)
def predict(f,te):
    a=m.predict(f['first'],te);b=m.predict(f['final'],te)
    v=signals(f,te)
    return route(f['rule'],a,b,v,f['scale'])
def route(rule,a,b,v,scale):
    signal,j,mode=rule
    risk=v[signal]/max(1e-9,scale[signal][j])
    if mode=='abstain':w=(risk<=1).astype(float)
    elif mode=='cap':w=1/np.maximum(1,risk)
    elif mode=='soft':w=1/(1+risk**3)
    elif mode=='linear':w=1/(1+risk)
    else:raise ValueError(mode)
    return a+w*(b-a)
def vote(seq,folds):
    logs=[];cache=[]
    for tr,te in folds:
        f,log=policyfit(dict(body=seq,rule=None),tr)
        a=m.predict(f['first'],te);b=m.predict(f['final'],te)
        obs=m.inputs(te)[2]/20
        target=np.array([t['truth']for t in te])
        cache.append((a,b,signals(f,te),f['scale'],obs,target))
    for signal in ('leverage','correction','joint'):
        for j in range(5):
            for mode in ('abstain','cap','soft','linear'):
                rule=[signal,j,mode]
                losses=[abs(route(rule,a,b,v,s)-y)*slope for a,b,v,s,slope,y in cache]
                e=np.concatenate(losses)
                logs.append(dict(rule=rule,mean=float(e.mean()),worst=float(e.max()),
                         risk=float(e.mean()+.15*e.max()+.16*np.quantile(e,.95))))
    return min(logs,key=lambda x:x['risk']),logs

def repair(folder):
    start=time.monotonic()
    work=root/'work-2'
    pilot=read(work/'pilot.json')['arms']
    parent=pilot['m1'];child=pilot['m2']
    if not (child['worst']>parent['worst'] or child['hits']<parent['hits']):
        raise ValueError('no physical regression')
    rows=read(root/'dev.json')['rows']
    folds=[(rows[j*128:j*128+128],rows[:j*128]+rows[j*128+128:]) for j in range(3)]
    search=read(work/'search.json')
    put(folder/'m0.json',[]);put(folder/'m1.json',read(work/'m1.json'))
    trace={}
    for group in search['history'][1:]:
        name=group['name'];winners=[];records=[]
        for trial in group['attempts']:
            seq=trial['program']
            win,attempts=vote(seq,folds)
            records.append(attempts);winners.append(win)
        i=min(range(len(winners)),key=lambda j:winners[j]['risk'])
        best=winners[i]
        program=dict(body=group['attempts'][i]['program'],rule=best['rule'])
        put(folder/(name+'.json'),program)
        trace[name]=dict(winner=i,results=records)
        print(name,best,program,flush=True)
    put(folder/'repair.json',dict(seconds=time.monotonic()-start,trace=trace))
if __name__=='__main__':repair(Path(sys.argv[1]))
