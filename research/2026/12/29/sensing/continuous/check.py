import json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
p=base.parent/'transfer'
pred=json.loads((p/'predictions.json').read_text())
truth=np.array(json.loads((p/'truth.json').read_text())['y'])
evidence=[]
for c,t in zip(pred['cases'],truth):
    r=c['rows'];a=r['second']
    branch=[['local','forced-fit'],['forced-ask','raw']][a['a']][a['f']]
    assert a['prediction']==r[branch]['prediction'] and a['buy']==r[branch]['buy']
    def errors(k):
        return abs(np.asarray(r[k]['prediction']).reshape(2,64).repeat(2,axis=0)-t).mean(1)
    baseline=np.min([errors(k) for k in ['fixed','classic','cut','restart','blank','frozen']],axis=0)
    best=np.min([errors(k)for k in ['local','forced-ask','forced-fit','raw']],axis=0)
    evidence.append(dict(task=c['task'],matches=branch,external=int((errors('second')<=.98*baseline).sum()),
                         hindsight_oracle=int((best<=.98*baseline).sum())))
print(json.dumps(evidence,indent=2))
