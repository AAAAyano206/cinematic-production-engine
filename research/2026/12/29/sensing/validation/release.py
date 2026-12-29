"""Check release-event uniqueness before comparing endpoint and separation speeds."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'impulse'))
import test as T
import numpy as np
data=T.read(T.base/'predictions.json')
out=[]
for i,(task,seed)in enumerate(T.cases(data['seeds'])):
    if not data['cases'][i]['law']['eligible']:continue
    q=T.inputs(seed)[2]
    a=T.C.simulate(task,q,4800)
    loaded=a['force']>0
    v=a['nodes']
    if task=='impact':gap=v[:,:,0]-v[:,:,2]
    elif task in ('pillar','crashbox'):gap=v[:,:,0]-v[:,:,2]
    else:gap=v[:,:,2]
    crossings=((gap[:,1:]<=0)&(gap[:,:-1]>0))
    segments=((~loaded[:,:-1])&loaded[:,1:]).sum(1)+loaded[:,0]
    last=(loaded.shape[1]-1)-loaded[:,::-1].argmax(1)
    event=crossings.argmax(1)
    assert (segments==1).all() and (crossings.sum(1)==1).all() and a['released'].all()
    assert (event>=last).all()
    out.append(dict(task=task,count=int(len(q)),min_steps=int((event-last).min()),
                    max_steps=int((event-last).max()),max_release_step=int(event.max()+1)))
T.write(T.base/'events.json',out)
