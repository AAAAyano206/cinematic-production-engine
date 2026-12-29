import sys,time
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from prepare import build,put
if __name__=='__main__':
    for seed in (4027101,4027102):
        t=time.monotonic()
        put(out/f'dev-{seed}.json',dict(build(seed),seconds=time.monotonic()-t))
