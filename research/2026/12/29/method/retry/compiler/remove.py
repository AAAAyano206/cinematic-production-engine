"""Keep the first parent and residual. Forbid extending the proposal language."""
import compile as base
from compile import *
def removal():
    t=time.monotonic()
    original=read(folder/'search.json')['history']['learn']
    require(original==induce('learn'),'cannot regenerate original')
    old=base.edits
    try:
        base.edits=lambda y,tests,p:old(y,tests,[])
        alt=induce('learn')
    finally:base.edits=old
    require(alt['trace'][0]==original['trace'][0],'changed first step')
    for k in ['residual','parent']:
        require(alt['trace'][1][k]==original['trace'][1][k],k)
    out=[]
    for i in [1,2]:
        label=f'dev-{4027000+i}'
        bank,_,_,tests=setup([label]);d=read(folder/(label+'.json'))
        m=read(folder/f'search-scored-{i}.json')['results']['new-learn']
        q=execute(alt['program'],bank,tests)[0];obs=[];changed=[]
        rows=[r for c in CELLS for r in d['groups'][c]['rows']]
        for j,(r,v) in enumerate(zip(rows,q,strict=True)):
            if m['q'][j]==v:obs.append(m['obs'][j])
            else:
                obs.append(oracle.sample(*r['public'][:2],v,r['hz']));changed.append(j)
        e=abs(np.array(obs)-[r['public'][-1]for r in rows]).reshape(4,64)
        out.append(dict(mean=e.mean(1).tolist(),worst=e.max(1).tolist(),obs=obs,q=q.tolist(),changed=changed))
        print(i,len(changed),e.mean(1),e.max(1))
    return dict(alternative=alt,batches=out,seconds=time.monotonic()-t)
if __name__=='__main__':put(folder/'remove.json',removal())
