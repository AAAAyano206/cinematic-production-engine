import sys,json,numpy as np,cv2 as cv,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'static'))
import recheck as audit
data={}
for name in ['brief','half','stamp','wide','spin']:
 p=d/(name+'.mp4');raw=json.loads(p.with_suffix('.json').read_text())
 vid=cv.VideoCapture(str(p));assert round(vid.get(5))==60 and len(raw['frames'])==240
 prof=[]
 for i,f in enumerate(raw['frames']):
    ok,frame=vid.read();assert ok
    assert abs(f['time']-i/60)<.0001
    a=cv.cvtColor(frame,cv.COLOR_BGR2GRAY).reshape(-1).tobytes()
    prof.append([audit.spoke_profile(a,z) for z in f['projected']])
 vid.release()
 votes=[[audit.apparent_step(a[j],b[j]) for a,b in zip(prof,prof[1:])] for j in (0,1)]
 data[name]=dict(sec=raw['seconds'],shutter=raw['shutter'],steps_wrong=[sum(x>0 for x in seq) for seq in votes],contrast_after_3s=float(np.std(np.array(prof)[180:]/20,axis=2).mean()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
print(json.dumps(data,indent=2))
