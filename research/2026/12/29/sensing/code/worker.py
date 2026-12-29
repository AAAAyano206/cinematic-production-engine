"""Short-lived policy process. JSON lines are the complete data interface."""
from lab import np,ensure
import policy as pol
import json

def send(**data):
    print(json.dumps(data,allow_nan=False,default=lambda v:v.tolist()),flush=True)

def arrays(obj):
    return {k:np.asarray(v)for k,v in obj.items()}

def main():
    msg=json.loads(input())
    x,p,y=map(np.asarray,(msg['x'],msg['pool'],msg['y']))
    program,mode=msg['program'],msg['mode']
    pair=pol.choose(program,x,y)
    if mode in ('fixed','classic','peak'):pair=[]
    if mode=='static':pair=['duration','impulse']
    send(pair=pair)
    initial=arrays(json.loads(input()))
    ensure(set(initial)==set(pair),'sensor mismatch')
    initial['peak']=y[:,None]
    if msg.get('locked') is not None:idx=msg['locked']
    else:_,idx=pol.select(program,x,initial,p,mode)
    send(buy=idx)
    final=json.loads(input())
    added=arrays(final['data'])
    data={k:np.vstack([initial[k],added[k]])for k in initial}
    ans=pol.execute(program,np.vstack([x,p[idx]]),data,pair,np.array(final['q']),mode)
    send(**ans)
if __name__=='__main__':main()
