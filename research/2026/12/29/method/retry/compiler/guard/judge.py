"""Independent of search scores. Raw proposals and individual failures are retained."""
import json
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parent
cells=['base','clock','material','both']
controls=['fixed','cut','fresh','reset','no-recipe','shuffle','discard']
def data(name):return json.loads((folder/name).read_text())
def require(ok):
    if not ok:raise ValueError('incomplete or inconsistent evidence')
def score(d,result):
    stats={}
    rows=[r for c in cells for r in d['groups'][c]['rows']]
    require(len(rows)==256)
    for j in range(64):
        a,b,c,e=[rows[j+64*i] for i in range(4)]
        require([r['hz'] for r in (a,b,c,e)]==[4800,9600]*2)
        require(a['public'][:2]==b['public'][:2] and c['public'][:2]==e['public'][:2])
        require(len({r['truth'] for r in (a,b,c,e)})==1)
        require(a['public'][1-j%2]==c['public'][1-j%2])
        require(all(.8<=v<=1.2 for v in a['public'][:2]))
        v=c['public'][j%2];require(.68<=v<=.78 if j%4<2 else 1.22<=v<=1.32)
    goal=np.array([r['public'][4]for r in rows])
    seen={}
    require(set(result['results'])==set(controls+['raw','m2','parent','live']))
    for k,r in result['results'].items():
        q=np.array(r['q']);require(q.shape==(256,) and np.all((8<=q)&(q<=28)))
        obs=np.array(r['obs']);require(obs.shape==(256,) and np.isfinite(obs).all())
        for j,v in enumerate(q):
            require(seen.setdefault((j,v),obs[j])==obs[j])
        e=abs(obs-goal).reshape(4,64)
        a=dict(mean=e.mean(1).tolist(),worst=e.max(1).tolist(),hits=(e<=1).sum(1).tolist())
        require(all(a[t]==r[t]for t in a))
        stats[k]=a
    require(len(seen)==result['calls'])
    answer={}
    for i,c in enumerate(cells):
        def gates(k,l):
            a,b=stats[k],stats[l]
            return [t for t,v in [('mean',b['mean'][i]>.98*a['mean'][i]),('worst',b['worst'][i]>a['worst'][i]),('hits',b['hits'][i]<a['hits'][i])] if v]
        gate1=gates('m2','parent');gate2=gates('parent','live')
        fail=[k for k in controls if 'mean' in gates(k,'live')]
        answer[c]=dict(first=gate1,second=gate2,controls=fail,passed=not(gate1 or gate2 or fail))
    return answer
def main():
    verdict=[];total=0
    for i in [1,2]:
        result=data(f'result-{i}.json')
        verdict.append(score(data(f'dev-{4027100+i}.json'),result))
        total+=result['calls']
    count=sum(item['passed']for v in verdict for item in v.values())
    x=dict(results=verdict,cells_passed=count,calls=total,eligible_for_review=count==8,production=False,
           action='request_independent_review' if count==8 else 'reject_and_keep_predecessor')
    with (folder/'decision.json').open('x')as f:json.dump(x,f,indent=2)
    print(x)
if __name__=='__main__':main()
