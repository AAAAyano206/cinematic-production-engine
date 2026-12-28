"""Fail closed on missing renders, duplicate viewpoints or bogus slow motion."""
from pathlib import Path
import hashlib,sys,json,gzip,subprocess as sp,numpy as np,cv2 as cv,time
cv.setNumThreads(1)
root=Path(__file__).resolve().parents[1];work=Path(sys.argv[1])
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def inspect(f,rate):
    m=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(f)]))['streams']
    assert len(m)==1
    a=m[0];assert (int(a['nb_frames']),a['avg_frame_rate'],float(a['duration']))==(480,f'{rate}/1',480/rate)
    return sp.check_output(['ffmpeg','-v','error','-i',str(f),'-map','0:v','-c','copy','-f','hash','-hash','sha256','-']).decode().strip()
for key in sys.argv[2:]:
    source=work/key;dest=root/key;dest.mkdir(exist_ok=True)
    rows=[];stills=[];imgs=set()
    for i in range(480):
        f=source/f'{i:04}.jpg';row=json.loads(f.with_suffix('.json').read_text())
        assert row['i']==i and row['device'].endswith('5090')
        row['source_sha256']=sha(f);imgs.add(row['source_sha256'])
        rows.append(row)
        if i in ([0,80,160,240,320,400] if key in ("sedan-j","sedan-k","sedan-l") else [0,95,191,287,383,479]):stills.append(cv.resize(cv.imread(str(f)),(480,270),interpolation=cv.INTER_AREA))
    assert len(imgs)==480
    view=np.array([r['eye'] for r in rows])
    az=np.degrees(np.unwrap(np.arctan2(view[:,1],view[:,0])))
    assert abs((az[-1]-az[0])-(359.25 if key in ("sedan-j","sedan-k","sedan-l") else 126))<.001 and np.std(np.diff(az))<.0001
    assert len({r['lens'] for r in rows})==1
    cv.imwrite(str(dest/'views.jpg'),np.vstack([np.hstack(stills[:3]),np.hstack(stills[3:])]),[1,94])
    video=dest/'normal.mp4';slow=dest/'slow.mp4'
    sp.run(['ffmpeg','-v','error','-y','-framerate','120','-i',str(source/'%04d.jpg'),'-frames:v','480','-vf','scale=in_range=full:out_range=tv,format=yuv420p','-c:v','libx264','-preset','fast','-crf','15','-threads','4','-movflags','+faststart',str(video)],check=True)
    sp.run(['bash',str(root.parent/'2026-12-28-vector/engine/conform.sh'),str(video),str(slow)],check=True)
    a=inspect(video,120);assert a==inspect(slow,24)
    (dest/'frames.json.gz').write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0))
    info=dict(key=key,normal=sha(video),slow=sha(slow),sample_hash=a,unique=480,frames=480,seconds=sum(p['time'] for p in rows),azimuth=[az[0],az[-1]],version=rows[0]['version'],samples=rows[0]['spp'])
    (dest/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
