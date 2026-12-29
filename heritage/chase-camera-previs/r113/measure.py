"""Aggregate GPU restarts. Score against independent hub observations only after fitting."""
import solve as s
from solve import D,cv2,xy,np,json
from copy import deepcopy
truth=deepcopy(s.obs)
runs=[json.loads(f.read_text()) for f in sorted(D.glob('edges-*.json'))]
assert len(runs)==8
records=[]
pred=np.array([[r['xy'] for r in run['rows']] for run in runs])
med=np.median(pred,0)
tiles=[]
no_tire=json.loads((D/'bundle.json').read_text())['cases'][-1]
for label in ['before','after']:
    s.obs=deepcopy(truth)
    for j,m in enumerate(runs[0]['rows']):
        if m['label']==label:s.obs[m['view']][m['name']]=med[j].tolist()
    reg=s.fit(36,True,True)
    # Fitted using visual rim contours *only* as wheel cues on the two side test views.
    res=[]
    for j,m in enumerate(runs[0]['rows']):
        if m['label']!=label: continue
        i,k=m['view'],m['name'];q=np.array(truth[i][k]);p=np.array(reg['views'][i]['points'][k])
        radius=reg['structure'][k][1]*np.linalg.norm(np.array(m['basis'])[0])/.255
        measured=float(np.linalg.norm(p-q))
        row=dict(view=i,hub=k,observed=med[j].tolist(),spread=float(np.max(np.linalg.norm(pred[:,j]-med[j],axis=1))),edge_error=float(np.linalg.norm(med[j]-q)),registered_error=measured,ratio=measured/radius)
        res.append(row)
        print(label,i,k,*np.round([row['spread'],row['edge_error'],measured,row['ratio']],3))
        if label=='after':
            x,y=q.astype(int)
            t=cv2.imread(str(D.parent/'wheels/final'/f'{i:02}.png'))[y-110:y+110,x-110:x+110].copy()
            def mark(v,c,r):cv2.circle(t,tuple(np.round(v-q+110).astype(int)),r,c,1,cv2.LINE_AA)
            mark(q,(255,255,255),9);mark(p,(109,255,61),5)
            if i in [3,6]:mark(np.array(no_tire['views'][str(i)]['points'][k]),(0,145,255),4)
            cv2.putText(t,f'0{i} {k[:2].upper()}  {measured:.1f}px',(8,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(236,248,249),1,cv2.LINE_AA)
            tiles.append(t)
    records.append(dict(label=label,result=res,model=reg))
(D/'score.json').write_text(json.dumps(records,indent=2)+'\n')
cv2.imwrite(str(D/'error.png'),np.vstack([np.hstack(tiles[:4]),np.hstack(tiles[4:])]))
