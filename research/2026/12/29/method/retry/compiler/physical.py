"""Evaluate proposals on public development episodes. Never new blind evidence."""
from compile import *
from experiment import blind
import sys
def run(i,tag):
    start=time.monotonic();label='dev-'+str(4027000+i)
    d=read(folder/(label+'.json'));tr=d['training']
    assert digest(d)==read(folder/('design-'+label+'.json'))['source']
    bank,_,_,tests=setup([label]);p=read(folder/(tag+'.json'))['policies']
    arms={k:bank[k][0] for k in ['m2','cut','fresh']}
    arms.update({'new-'+k:execute(v,bank,tests)[0] for k,v in p.items()})
    fixed=blind.old.retrain([t['public'] for t in tr],[t['truth'] for t in tr])
    rows=[t for c in CELLS for t in d['groups'][c]['rows']]
    arms['fixed']=blind.infer('fixed',fixed,[t['public']for t in rows])
    cache={};result={}
    for k,q in arms.items():
        obs=[]
        for j,(t,u) in enumerate(zip(rows,q,strict=True)):
            key=j,float(u)
            if key not in cache:cache[key]=oracle.sample(*t['public'][:2],u,t['hz'])
            obs.append(cache[key])
        e=abs(np.array(obs)-np.array([t['public'][-1] for t in rows])).reshape(4,64)
        result[k]=dict(q=np.array(q).tolist(),obs=obs,mean=e.mean(1).tolist(),worst=e.max(1).tolist(),hits=(e<=1).sum(1).tolist())
        print(i,k,e.mean(1).round(5),e.max(1).round(4),flush=True)
    put(folder/(tag+'-scored-'+str(i)+'.json'),dict(results=result,calls=len(cache),seconds=time.monotonic()-start))
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
