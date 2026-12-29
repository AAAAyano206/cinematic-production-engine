"""Recompute all gates and rerun deterministic proposal induction on the same public inputs."""
from strict import *
from copy import deepcopy
data=read(home/'strict.json')
def audit(log):
    parent=[];miss=0
    for step in log:
        ensure(parent==step['parent']and miss<2,'invalid continuation')
        ref=np.array(step['reference'])
        compare={}
        for name,g in step['arms'].items():
            eligible=[]
            ensure(len(g['metrics'])==12,'wrong number')
            for j,record in enumerate(g['metrics']):
                a=np.array(record['metrics'])
                checks=(a<=ref) & np.isfinite(a)
                checks[:,:,0]=(ref[:,:,0]>0)&(a[:,:,0]<=.98*ref[:,:,0])
                ensure(record['passed']==int(checks.all(2).sum())and record['ok']==bool(checks.all()),'gate')
                if record['ok']:eligible.append(j)
            j=min(eligible,key=lambda k:g['metrics'][k]['loss'])if eligible else None
            ensure(j==g['best'],'incorrect winner')
            compare[name]=g['metrics'][j] if j is not None else None
        live=compare['live']
        ok=live is not None and (not parent or all(item is None or item['predictions']!=live['predictions'] for item in [compare['cut'],compare['erase']]))
        ensure(ok==step['accepted']and step['after']==(live['program'] if ok else parent),'promotion')
        parent=step['after'];miss=0 if ok else miss+1
    ensure(miss==2 or len(log)==6,'premature exit')
def test():
    audit(data['log'])
    for field in range(4):
        bad=deepcopy(data['log'])
        arm=bad[0]['arms']['live']
        v=arm['metrics'][arm['best']]['metrics']
        v[0][0][field]=bad[0]['reference'][0][0][field]+1.
        try:audit(bad)
        except ValueError:continue
        raise AssertionError(field)
    t=time.monotonic()
    ensure(digest(run())==digest(data['log']),'generation')
    print('strict replay matches, 4 single-cell regressions rejected',time.monotonic()-t)
if __name__=='__main__':test()
