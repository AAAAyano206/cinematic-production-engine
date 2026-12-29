"""Reconstruct each batch from the published seed without touching the locks."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from trial import *

def run():
    begin=time.monotonic()
    pred=read(OUT/'predictions.json')
    verify(pred['seeds'])
    label=read(OUT/'truth.json')
    ensure(sha(OUT/'predictions.json')==label['lock']['predictions'],'hash')
    banks={a:read(OUT/(b+'.json'))['methods'] for a,b in [('A','development'),('B','active')]}
    for i,(t,s) in enumerate(batch(pred['seeds'])):
        replay=case(t,s,banks)
        ensure(replay==pred['cases'][i],'non-identical worker result')
        ensure(np.array_equal(truth(t,inputs(s)[2]),label['y'][i]),'physical replay error')
        print(i,t,len(replay['rows']),replay['unique'])
    print('replay exact',time.monotonic()-begin)
if __name__=='__main__':run()
