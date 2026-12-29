"""Score fresh development. Compare all arms on identical physical conditions."""
from repair import *
from experiment import blind
def apply(rules,bank,tr,te,cache):
    y=bank['m2'].copy()
    region=np.array([max(abs(t['public'][j]-1) for j in (0,1))>.2 for t in te])
    X=coordinates(te)[1]
    for i,program in enumerate(rules):
        for node in program:
            k=digest(node['recipe'])
            if k not in cache:cache[k]=construct(tr,te,node['recipe'])
            q=cache[k][0]
            v=run_rule(y,q,channels(y,q,bank,X),node)
            y=np.where(region==i,v,y)
    return y
def policies():
    db=read(out/'repaired.json')['results']
    db['no-recipe']=read(out/'ablation.json')['cut']
    policies={m:[domain['active']for domain in pair]for m,pair in db.items()}
    policies['parent']=[v[:1] for v in policies['live']]
    policies['raw']=[[dict(r['history'][0]['best'],guard=[])]for r in read(out/'archive.json')['results']['live']]
    return policies
def solve(i):
    start=time.monotonic()
    d=read(out/f'dev-{4027100+i}.json')
    tr,te=unpack(d);rows=[t for c in CELLS for t in d['groups'][c]['rows']]
    proposals={k:scorestyle(plan,tr,te)[0]for k,plan in plans().items() if k!='ancestor'}
    model=blind.old.retrain([r['public'] for r in tr],[r['truth'] for r in tr])
    proposals['fixed']=blind.infer('fixed',model,[r['public'] for r in rows])
    cache={}
    for name,rules in policies().items():
        proposals[name]=apply(rules,proposals,tr,te,cache)
    points={};results={}
    for name,q in proposals.items():
        obs=[]
        for j,(r,v) in enumerate(zip(rows,q,strict=True)):
            k=j,float(v)
            if k not in points:points[k]=oracle.sample(*r['public'][:2],v,r['hz'])
            obs.append(points[k])
        e=abs(np.array(obs)-[r['public'][4]for r in rows]).reshape(4,64)
        results[name]=dict(q=q.tolist(),obs=obs,mean=e.mean(1).tolist(),worst=e.max(1).tolist(),hits=(e<=1).sum(1).tolist())
        print(i,name,e.mean(1).round(5),e.max(1).round(4),flush=True)
    put(out/f'result-{i}.json',dict(results=results,calls=len(points),seconds=time.monotonic()-start,
            choices={k:info for k,(v,info)in cache.items()},source=digest(d)))
if __name__=='__main__':solve(int(sys.argv[1]))
