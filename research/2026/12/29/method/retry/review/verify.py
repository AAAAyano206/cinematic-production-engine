"""Post-opening verification independent of the original run's decision flag."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import *
sha=blind.sha
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
def audit():
    require(sha(here/'seal.json')=='28b2ac618c2326121096b5435a31af0c72e29ffffd0207654e21c035ae74e1f4','seal')
    require(manifest()==read(here/'seal.json'),'modified code or data')
    seeds=read(here/'opened.json')['seeds']
    check_seeds(seeds)
    allrows=set()
    for n in ['edges','dev','collar']:
        allrows.update(tuple(t['public'][:2]) for t in read(root/(n+'.json'))['rows'])
    for j in (1,2):
        past=read(root/f'batch-{j}.json')
        for rows in [past['training'],past['checks']]+[g['rows'] for g in past['groups'].values()]:
            allrows.update(tuple(t['public'][:2]) for t in rows)
    groups=[];calls=0
    for i,seed in enumerate(seeds,1):
        b=read(here/f'batch-{i}.json');g=b['groups'];groups.append(g)
        u,v,w=np.random.SeedSequence(seed).spawn(3)
        rng=np.random.default_rng(u)
        a,c,y=[np.cos(np.pi*(rng.permutation(768)+rng.random(768))/768) for _ in range(3)]
        for rows,want in [(b['training'],zip(1+.2*a,1+.2*c,18+9*y)),(b['checks'],(p for p,q in draws(v,48)))]:
            for row,prm in zip(rows,want,strict=True):
                close([*row['public'][:2],row['truth']],prm)
                require(row['hz']==4800,'support frequency')
                key=tuple(row['public'][:2]);require(key not in allrows,'support reused');allrows.add(key)
        history=b['trace']['history']
        cache=iter([z for h in history for name in ('before','after') for z in h[name]['measured']])
        vals,rebuilt=forecasts(b['training'],b['checks'],g,lambda *_:next(cache))
        require(rebuilt==b['trace'] and next(cache,None) is None,'rebuilding predictors')
        want=list(draws(w,N))
        for j,c in enumerate(CELLS):
            rows=g[c]['rows']
            for r,t in zip(rows,want,strict=True):
                close([*r['public'][:2],r['truth']],t[j//2])
                if j%2==0:
                    key=tuple(r['public'][:2]);require(key not in allrows,'reused blind material');allrows.add(key)
            for arm in ARMS:
                close(vals[arm][N*j:N*(j+1)],g[c]['arms'][arm]['proposal'])
        require(b['calls']==2448+24*len(history)+4*N*13,'budget')
        calls+=b['calls']
    v=read(here/'verdict.json')
    require(v.pop('calls')==calls,'calls')
    v.pop('seconds')
    require(paired(groups)==v,'verdict mismatch')
    print('2 batches, 512 rows, 5120 proposals and all tests reproduced',calls)
if __name__=='__main__':audit()
