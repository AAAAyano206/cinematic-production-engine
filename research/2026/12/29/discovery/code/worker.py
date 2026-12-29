"""Fresh worker for one arm and one episode. There is no task name or seed in either message."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baselines
from language import fit,select
from design import ensure,np
def pick(arm,program,x,y,pool):
    if arm in ('fixed','passive'):return list(range(24)),None
    if arm in ('classic','classic-design'):
        return baselines.acquire(x,y,pool,24).tolist(),None
    return select(program[0] if isinstance(program,list) else program,x,y,pool,24)
def estimate(arm,program,x,y,q):
    if arm=='fixed':return baselines.predict(x,y,q),None
    if arm in ('classic','classic-fit'):return baselines.strong(x,y,q),None
    v,_,_,log=fit(program[1] if isinstance(program,list) else program,x,y,q)
    return v,log
def run():
    opening=json.loads(input())
    ensure(set(opening)=={'arm','program','x','y','pool'},'invalid fields')
    arm,p=opening['arm'],opening['program']
    x,y,pool=[np.array(opening[k])for k in ['x','y','pool']]
    t=time.monotonic();idx,log=pick(arm,p,x,y,pool)
    print(json.dumps(dict(indices=idx,log=log,seconds=time.monotonic()-t),allow_nan=False),flush=True)
    reply=json.loads(input())
    ensure(set(reply)=={'bought','q'}and len(reply['bought'])==24,'measurement budget')
    t=time.monotonic()
    v,trace=estimate(arm,p,np.vstack([x,pool[idx]]),np.r_[y,reply['bought']],np.array(reply['q']))
    print(json.dumps(dict(pred=v.tolist(),trace=trace,seconds=time.monotonic()-t),allow_nan=False),flush=True)
if __name__=='__main__':run()
