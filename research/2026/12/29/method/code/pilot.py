"""Development only. Do not load unopened seeds or blind test outputs."""
import json,sys,time
from pathlib import Path
import numpy as np
from data import root,put
import oracle,method
sys.path.insert(0,str(root.parent/'2026-12-29-recursion/code'))
import proposer
def main(dest):
    start=time.monotonic()
    data=json.loads((root/'dev.json').read_text())
    assert data['deps']==oracle.dependencies()
    tr=data['rows'][:128];dev=data['rows'][384:]
    report={}
    for name in ['m0','m1','m2','cut','fixed']:
        if name=='fixed':
            model=proposer.retrain([t['public'] for t in tr],[t['truth'] for t in tr])
            pred=proposer.propose(model,[t['public'] for t in dev])
        else:
            model,_=method.fit(json.loads((dest/(name+'.json')).read_text()),tr)
            pred=method.predict(model,dev)
        mm=[oracle.sample(*t['public'][:2],v,4800) for v,t in zip(pred,dev)]
        e=abs(np.array(mm)-[t['public'][4] for t in dev])
        report[name]=dict(mean=float(e.mean()),worst=float(e.max()),hits=int(sum(e<=1)),mm=mm,proposal=pred.tolist(),model=model)
        print(name,report[name]['mean'],report[name]['worst'],report[name]['hits'],flush=True)
    put(dest/'pilot.json',dict(arms=report,seconds=time.monotonic()-start))
if __name__=='__main__':main(Path(sys.argv[1]))
