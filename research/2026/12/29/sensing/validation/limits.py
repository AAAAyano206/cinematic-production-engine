"""Post-hoc bounds on the archived forecast space. Never used for selection."""
import json
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'impulse'
tables=json.loads((p/'scores.json').read_text())['tables']
data=json.loads((p/'predictions.json').read_text())
truth=json.loads((p/'truth.json').read_text())
names=['first','second','free','original']
ext=['cut','frozen','fixed','classic','anchor','scalar']
summary=[]
for i,case in enumerate(data['cases']):
    limit=np.min([np.array(tables[k][i])[:,0] for k in ext],axis=0)*.98
    scores=np.min([np.array(tables[k][i])[:,0] for k in names],axis=0)
    pred=np.array([case['predictions'][k]for k in names]).reshape(-1,2,64).repeat(2,axis=1)
    y=np.array(truth['y'][i])
    optimistic=abs(y-np.clip(y,pred.min(0),pred.max(0))).mean(1)
    summary.append(dict(rig=truth['times'][i]['task'],batch=1+i//7,
                    any_program=int((scores<=limit).sum()),any_convex_average=int((optimistic<=limit).sum()),
                    cap=limit.tolist(),convex_error_floor=optimistic.tolist()))
print(json.dumps(dict(any_program=sum(v['any_program']for v in summary),
     any_convex_average=sum(v['any_convex_average']for v in summary),cases=summary),indent=2))
