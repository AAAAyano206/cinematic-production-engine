"""Search real control inputs, rejecting earlier physics violations before ranking the visible changes."""
import sys,json,concurrent.futures as futures
from pathlib import Path
import numpy as np
from dataclasses import replace,asdict
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'2026-12-28-vector'/'motion'))
from generate import MANEUVERS,simulate,validate,DT,HEADER
def propose(n,g):
    m=MANEUVERS[n]
    if n==2:
        return replace(m,initial_speed=9.5,controls=tuple((t*(1-.035*g) if t<4 else t,ang*(3.6-.12*g),.11,b,r) for t,ang,d,b,r in m.controls))
    if n==3:
        return replace(m,recovery=tuple(t+g*.010 for t in m.recovery))
    return replace(m,controls=tuple((t-(g*.042 if .73<=t<=.94 else 0),a,d,max(b,g*.15) if t==1.19 else b,r) for t,a,d,b,r in m.controls))
def one(arg):
    n,g=arg
    m=propose(n,g)
    x,d=simulate(m)
    s=np.hypot(x[:,4],x[:,5]);a=np.degrees(x[:,7]);y=np.degrees(x[:,3])
    item=dict(stage=n,step=g,yaw=float(abs(y).max()),lateral=float(abs(x[:,2]).max()),speed_loss=float(s[:1500].max()-s.min()),steer_range=float(np.ptp(a)),strong_reverse_s=float((a<-10).sum()/1200))
    if abs(y).max()>23 or abs(x[:,2]).max()>16:
        item['reject']='heading_and_lateral_bounds'
    else:
        try:
            facts=validate(n,x,d,simulate(m,dt=DT/2)[0])
            item.update(validated=facts,controls=asdict(m))
        except ValueError as e:item['reject']=str(e).split('. Metrics')[0]
    return item,x
if __name__=='__main__':
    group=[(n,g) for n,end in [(2,10),(3,5),(6,6)] for g in range(end)]
    scores=[];best={}
    with futures.ProcessPoolExecutor(4) as pool:
        for item,x in pool.map(one,group):
            n=item['stage'];scores.append(item)
            if 'reject' in item:continue
            score=item[{2:'steer_range',3:'strong_reverse_s',6:'speed_loss'}[n]]
            if n not in best or score>best[n][0]:
                best[n]=(score,item['step'])
                np.savetxt(root/f'chart{n}.csv',x,delimiter=',',header=HEADER,comments='',fmt='%.9f')
    (root/'control.json').write_text(json.dumps(dict(best=best,history=scores),indent=2,default=lambda x:x.item())+'\n')
    print(best)
    assert len(best)==3
