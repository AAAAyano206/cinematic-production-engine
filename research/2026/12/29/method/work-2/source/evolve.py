"""A search over executable proposal transformations; outer search stays fixed."""
import json, time, sys
from pathlib import Path
import numpy as np
import method as m
from data import root,put
def evaluate(prog,folds):
    errors=[]; streams=[]
    for train,test in folds:
        predictor,trace=m.fit(prog,train)
        pred=m.predict(predictor,test)
        delta=abs(pred-[r['truth'] for r in test])*m.inputs(test)[2]/20
        errors.extend(delta.tolist())
        streams.append(m.digest([r['actions'] for r in trace['candidates']]))
    return dict(mean=float(np.mean(errors)),worst=max(errors),q95=float(np.quantile(errors,.95)),
                hits=sum(e<=1 for e in errors),streams=streams,loss=float(np.mean(errors)+.08*max(errors)+.2*np.quantile(errors,.95)))
def evolve(rows,dest,seed,width):
    folds=[(rows[j*128:j*128+128],rows[:j*128]+rows[j*128+128:384]) for j in range(3)]
    init=evaluate([],folds)
    put(dest/'m0.json',[])
    prev=[];monitor=init
    report=dict(initial=init,history=[])
    for g in (1,2):
        # Both arms use precisely the same first round. In round two only
        # one can access the first winner, the other draws fresh equal-depth prefixes.
        prev=json.loads((dest/f'm{g-1}.json').read_text())
        pool=m.mutations(seed+g,width)
        prefix=m.mutations(seed+g+710,width)
        for reset in ([False,True] if g==2 else [False]):
            trials=[]
            for j,v in enumerate(pool):
                child=([prefix[j]] if reset else prev)+[v]
                result=evaluate(child,folds)
                trials.append(dict(program=child,**result))
            champion=min(trials,key=lambda a:a['loss'])
            good=(champion['mean']<=.98*monitor['mean'] and champion['worst']<=monitor['worst']
                  and champion['hits']>=monitor['hits'] and champion['streams']!=monitor['streams'])
            name='cut' if reset else 'm'+str(g)
            put(dest/(name+'.json'),champion['program'])
            report['history'].append(dict(name=name,parent='clean' if reset else f'm{g-1}',
                                          attempts=trials,winner=trials.index(champion),gate=good))
            print(name,champion['mean'],champion['worst'],good,champion['program'],flush=True)
            if not reset:monitor=champion
    put(dest/'search.json',report)
if __name__=='__main__':
    start=time.monotonic()
    rows=json.loads((root/'dev.json').read_text())['rows']
    evolve(rows,Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
    print(round(time.monotonic()-start,3))
