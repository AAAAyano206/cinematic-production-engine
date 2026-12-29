"""Same submitted points, no new optimization or task selection."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import *
sha=blind.sha
def main():
    start=time.monotonic()
    require(read(here/'seal.json')==manifest(),'unsealed')
    result=[]
    for j in (1,2):
        f=here/f'batch-{j}.json'
        g=read(f)['groups']
        for c in CELLS:
            group=g[c];delta=[];full=[]
            for i,r in enumerate(group['rows']):
                a,b,l,h,t=r['public']
                calls=[(8,l),(28,h),(r['truth'],t)]+[(g0['proposal'][i],g0['measured'][i]) for g0 in group['arms'].values()]
                for k,y in calls:
                    actual=oracle.sample(a,b,k,r['hz'])
                    delta.append(abs(actual-y))
                if i==0:
                    record=group['arms']['m2']
                    A=oracle.run(a,b,record['proposal'][i],r['hz'],full=True)
                    B=oracle.run(a,b,record['proposal'][i],r['hz'])
                    full=[float(abs(x-y).max()) for x,y in zip(A,B)]
            result.append(dict(batch=j,hash=sha(f),cell=c,replay=len(delta),max_abs_mm=max(delta),full=full))
    print(json.dumps(dict(rows=result,seconds=time.monotonic()-start),indent=2))
if __name__=='__main__':main()
