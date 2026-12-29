"""New, explicitly public diagnostic episodes. No hidden seed used."""
import sys,time
from pathlib import Path
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
from experiment import np,draws,support,measure,put,CELLS
def build(seed):
    x,y=np.random.SeedSequence(seed).spawn(2)
    tr=support(x,768)
    tasks=list(draws(y,64))
    groups={c:dict(rows=[measure(t[i],hz)for t in tasks]) for c,(i,hz) in zip(CELLS,[(0,4800),(0,9600),(1,4800),(1,9600)],strict=True)}
    return dict(seed=seed,training=tr,groups=groups,calls=3072)
if __name__=='__main__':
    for seed in (4027001,4027002):
        start=time.monotonic();d=build(seed)
        put(folder/f'dev-{seed}.json',dict(d,seconds=time.monotonic()-start))
