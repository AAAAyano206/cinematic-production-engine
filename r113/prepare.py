"""Encode the actual R111 and candidate images for label-free side-rim localization."""
from solve import *
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('output',type=Path)
a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
v=json.loads((D/'bundle.json').read_text())['cases'][-1]
assert v['exclude_tire'] and v['hold']==36
m=json.loads((D.parent/'wheels/calibration.json').read_text())['images']
b=D.parent.parent/'2026-12-28-parallax107'
out=[];meta=[]
for label in ('before','after'):
    for j in [2,3,4,6]:
        src=b/m[f'{j:02}'] if label=='before' else D.parent/'wheels/final'/f'{j:02}.png'
        img=cv2.imread(str(src),0)
        P=np.array(v['views'][str(j)]['P'])
        for k in ('f','r'):
            name=('r' if j==6 else 'l')+k+'_hub'
            mid=np.array(v['structure'][name]); c=xy(P,mid)
            base=np.array([xy(P,mid+e*.255)-xy(P,mid-e*.255) for e in np.eye(3)[1:]])/2
            x,y=np.rint(c).astype(int)
            out.append(img[y-144:y+145,x-144:x+145])
            meta.append(dict(label=label,view=j,name=name,origin=[int(x),int(y)],basis=base.tolist()))
np.save(a.output/'gray.npy',np.stack(out))
(a.output/'init.json').write_text(json.dumps(meta,indent=2)+'\n')
