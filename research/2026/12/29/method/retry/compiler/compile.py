"""Grow a conditional generator, including its language of permitted next edits."""
from induce import *
def setup(labels):
    recs=[read(folder/('design-'+s+'.json')) for s in labels]
    def get(k):return np.array([r[k]for r in recs])
    def collect(k):return {n:np.array([r[k][n]for r in recs]) for n in recs[0][k]}
    return collect('pred'),get('truth'),get('scale'),collect('tests')
def edits(base,tests,program):
    # Each accepted branch defines residual subdomains that future edits can refine.
    domains={(k,):mask for k,mask in tests.items()}
    for node in program:
        p=tuple(node['if'])
        if len(p)>=2 or p==('all',):continue
        for key,mask in tests.items():
            if key!='all' and key!=p[0]:
                subset=mask & tests[p[0]]
                if subset.sum()>=48 and subset.sum()<min(mask.sum(),tests[p[0]].sum()):
                    domains[tuple(sorted([key,p[0]]))]=subset
    return domains
def execute(program,bank,tests):
    y=bank['m2'].copy()
    for node in program:
        live=np.logical_and.reduce([tests[k] for k in node['if']])
        y[live]=y[live]+node['fraction']*(bank[node['synthesize']][live]-y[live])
    return y
def risk(e):
    E=abs(e).reshape(len(e),4,-1)
    return E.mean(2)+.018*E.max(2)
def induce(mode,depth=2):
    bank,truth,span,tests=setup(['batch-1','batch-2'])
    p=[];log=[];rng=np.random.default_rng(31707)
    keys=[str(i) for i in range(len(dictionary()))]
    for level in range(depth):
        # Re-read the parent as a program. No saved fitted regressors.
        y=execute(p,bank,tests)
        err=(y-truth)*span
        baseline=risk(err)
        residual=err.copy()
        perm=rng.permutation(64)
        if mode=='shuffle':residual=err.reshape(2,4,64)[:,:,perm].reshape(2,-1)
        if mode=='cut' and level>0:residual=(bank['m2']-truth)*span
        domains=edits(y,tests,p)
        # Generate interventions opposite to the signed error, then test a
        # matched shortlist using the actual development objective in every arm.
        modes=list(domains)
        masks=np.stack(list(domains.values()))
        direction=(np.stack([bank[k]for k in keys])-y)*span
        norm=baseline.repeat(64,axis=1)
        R=(residual/norm).reshape(-1)
        D=(direction/norm).reshape(len(direction),-1)
        M=masks.reshape(len(masks),-1).astype(float)
        dot=-M@(D*R).T
        power=M@(D*D).T+1e-10
        frac=np.clip(np.round(4*dot/power)/4,.25,1.)
        score=2*frac*dot-frac**2*power
        if mode=='fresh':
            score=rng.standard_normal(size=score.shape)
            frac=rng.choice([.25,.5,.75,1.],size=frac.shape)
        # Equal number of executable proposals, no access to validation rows.
        trials=[]
        for ix in np.argsort(-score.ravel(),kind='stable')[:24]:
            j,k=np.unravel_index(ix,score.shape)
            node={'if':list(modes[j]),'synthesize':keys[k],'fraction':float(frac[j,k])}
            q=execute(p+[node],bank,tests)
            rel=risk((q-truth)*span)/baseline
            val=rel.mean()+.25*rel.max()+.12*rel.mean(0).max()
            trials.append(dict(node=node,cost=float(val),ratio=rel.tolist(),priority=float(score[j,k])))
        best=min(trials,key=lambda t:t['cost'])
        log.append(dict(parent=digest(p),residual=digest(residual.tolist()),domains=len(modes),trials=trials,selected=best['node']))
        p=p+[best['node']]
    return dict(program=p,trace=log)
def develop():
    start=time.monotonic()
    history={mode:induce(mode) for mode in ['learn','shuffle','cut','fresh']}
    policies={k:v['program']for k,v in history.items()}
    policies['parent']=policies['learn'][:-1]
    bank,truth,span,tests=setup(['dev-4027001','dev-4027002'])
    results={}
    for k in ['m2','cut','fresh',*['new-'+n for n in policies]]:
        q=bank[k] if k in bank else execute(policies[k[4:]],bank,tests)
        e=abs((q-truth)*span).reshape(2,4,64)
        results[k]=dict(mean=e.mean(2).tolist(),worst=e.max(2).tolist())
        print(k,e.mean(2).round(4).flatten(),e.max(2).round(3).flatten(),flush=True)
    for k,v in policies.items():print(k,v)
    return dict(history=history,policies=policies,development=results,seconds=time.monotonic()-start)
if __name__=='__main__':put(folder/'search.json',develop())
