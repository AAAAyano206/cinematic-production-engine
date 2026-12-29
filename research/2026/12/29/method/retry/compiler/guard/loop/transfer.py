"""Replay on spent public development episodes only. Deduplicate simulator calls."""
from iterate import *
import check
def run(i):
    start=time.monotonic()
    d=read(out/f'dev-{4027100+i}.json')
    tr,te=unpack(d)
    rows=[r for c in CELLS for r in d['groups'][c]['rows']]
    original=read(out/f'result-{i}.json')['results']
    points={}
    for record in original.values():
        for j,(x,y) in enumerate(zip(record['q'],record['obs'],strict=True)):
            require(points.setdefault((j,x),y)==y,'conflicting cached value')
    n=len(points)
    bank={k:np.array(original[k]['q'])for k in ('m2','cut','fresh')}
    programs=read(path/'history.json')['results']
    cache={};results={}
    for k,pair in programs.items():
        rules=[r['active']for r in pair]
        for depth in range(1,max(map(len,rules))+1):
            q=check.apply([r[:depth]for r in rules],bank,tr,te,cache)
            obs=[]
            for j,(r,v)in enumerate(zip(rows,q,strict=True)):
                key=j,float(v)
                if key not in points:points[key]=oracle.sample(*r['public'][:2],v,r['hz'])
                obs.append(points[key])
            e=abs(np.array(obs)-[r['public'][4]for r in rows]).reshape(4,64)
            results[k+str(depth)]=dict(q=q.tolist(),obs=obs,mean=e.mean(1).tolist(),worst=e.max(1).tolist(),hits=(e<=1).sum(1).tolist())
            print(i,k,depth,e.mean(1).round(6),e.max(1).round(5))
    put(path/f'replay-{i}.json',dict(results=results,calls=len(points)-n,seconds=time.monotonic()-start))
if __name__=='__main__':
    for i in (1,2):run(i)
