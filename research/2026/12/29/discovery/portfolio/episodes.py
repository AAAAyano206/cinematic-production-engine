"""New public source episodes including two formerly held-out mechanisms."""
from pathlib import Path
import sys,time
home=Path(__file__).resolve().parent
root=next(p for p in home.parents if (p/'research/2026-12-29-discovery/code').is_dir())
sys.path.insert(0,str(root/'research/2026-12-29-discovery/code'))
from design import *
SOURCE=('suspension','tire','roof','impact')
TRANSFER=('belt','pillar')
def generate():
    start=time.monotonic()
    result=[]
    for i in range(4):
        for j,name in enumerate(SOURCE):
            seed=283016+i*101+j
            x,pool,q=inputs(seed)
            bank=simulate(name,np.vstack([x,pool]),4800)
            result.append(dict(seed=seed,task=name,initial=bank[:24].tolist(),pool=bank[24:].tolist(),truth=target(name,q).tolist()))
    return dict(episodes=result,calls=472*len(result),seconds=time.monotonic()-start)
if __name__=='__main__':write(home/'sources.json',generate())
