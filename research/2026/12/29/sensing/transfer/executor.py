from learn import *
import json
sys.path.insert(0,str(ROOT/"code"))
from worker import send,arrays

def execute():
    msg=json.loads(input())
    m=msg['method']
    p=m['program']
    mode=msg['name']
    x,pool,y=map(np.asarray,[msg['x'],msg['pool'],msg['y']])
    base=mode in ('fixed','classic','local')
    pair=[] if base else pol.choose(p,x,y)
    send(pair=pair)
    data=arrays(json.loads(input()))
    data['peak']=y[:,None]
    a=f=0
    if base:
        idx=pol.baselines.acquire(x,y,pool,24).tolist() if mode=='classic' else list(range(24))
    else:
        _,profile,idx=draw(p,x,data,pool)
        a=interpret(m['ask'],profile)
        if mode in ('raw','forced-ask'):a=1
        if mode in ('fit-only','forced-fit'):a=0
        if not a:idx=list(range(24))
    send(buy=idx,a=a)
    final=json.loads(input())
    z=arrays(final['data'])
    q=np.array(final['q'])
    paid={k:np.vstack([data[k],z[k]])for k in data}
    X=np.vstack([x,pool[idx]])
    if base:
        fn=dict(fixed=pol.baselines.predict,classic=pol.baselines.strong,
                local=lambda a,b,c:pol.estimate(None,a,b,None,c))[mode]
        v=fn(X,paid['peak'][:,0],q)
    else:
        state,local,extra=fit(p,X,paid,q,pair)
        f=interpret(m['fit'],state)
        if mode in ('ask-only','forced-ask'):f=0
        if mode in ('raw','forced-fit'):f=1
        v=extra if f else local
    send(f=f,prediction=v)
if __name__=='__main__':execute()
