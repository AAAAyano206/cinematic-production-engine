"""Change only the feedback to the proposal rule. Replay only changed decisions on spent data."""
from pathlib import Path
import sys,inspect,tempfile,contextlib,io,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import learner,router
from experiment import oracle
from experiment import plans,read,here,scorestyle,align,CELLS,np,put,digest
def run():
    start=time.monotonic()
    orig=inspect.getsource(learner.search)
    same=plans()['m2']
    db=read(here/'generation/trace.json')['archive']['m2']
    assert orig.count('clock>shift*.15')==1
    output={}
    for label,code in [('identity',orig),('rotate',orig.replace("np.array(parent['means'])","np.array(elites[(i+1)%12]['means'])")),
                       ('reverse',orig.replace('clock>shift*.15','clock<=shift*.15'))]:
        ns=vars(learner).copy()
        exec(compile(code,'<feedback-intervention>','exec'),ns)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path=Path(tmp);folder=path/'generation'
            ns['search'](folder)
            router.here=path
            router.assemble()
            archive=read(folder/'trace.json')['archive']['m2']
            assert all((a['gene'],a['parent'])==(b['gene'],b['parent']) for a,b in zip(db,archive,strict=True))
            if label=='identity':assert db==archive
            alt=dict(same,wide=read(folder/'m2-route.json')['global'])
            counts=[];effects=[]
            for j in [1,2]:
                b=read(here/f'batch-{j}.json');te=[]
                for c in CELLS:
                    r=b['groups'][c]['rows']
                    te.extend(dict(public=x) for x in align([t['public']for t in r],r[0]['hz'],read(here/'clock.json')))
                q=scorestyle(alt,b['training'],te)[0].reshape(4,-1)
                if label=='rotate':
                    for k,v in zip(CELLS[2:],q[2:]):
                        g=b['groups'][k];rows=g['rows']
                        obs=np.array([oracle.sample(*r['public'][:2],x,r['hz']) for x,r in zip(v,rows,strict=True)])
                        goal=np.array([r['public'][4] for r in rows])
                        effects.append(dict(batch=j,cell=k,obs=obs.tolist(),observed=float(abs(np.array(g['arms']['m2']['measured'])-goal).mean()),rotated=float(abs(obs-goal).mean())))
                counts.append([int(np.count_nonzero(abs(y-np.array(b['groups'][c]['arms']['m2']['proposal']))>1e-10))for c,y in zip(CELLS,q)])
            output[label]=dict(program=digest(alt),changed_candidates=sum(a['program']!=b['program'] for a,b in zip(db,archive)),
                changed_slots=sum(a!=b for a,b in zip(same['wide'],alt['wide'])),changed_guesses=counts,effects=effects)
            if label=='identity':assert alt==same and not np.any(counts)
        print(label,[(t["observed"],t["rotated"]) for t in effects],flush=True)
    put(Path(__file__).with_name('contrast.json'),dict(results=output,seconds=time.monotonic()-start))
if __name__=='__main__':run()
