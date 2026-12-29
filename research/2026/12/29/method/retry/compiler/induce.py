"""Counterfactual program induction. Only program trees cross episodes."""
from prepare import folder
from experiment import (here, read, put, digest, np, align, coordinates, CELLS,
                        plans, scorestyle, kernel, oracle, require, time)
def unpack(d):
    rows=[]
    for c in CELLS:
        r=d['groups'][c]['rows']
        rows.extend(dict(public=x,hz=r[0]['hz']) for x in align([t['public']for t in r],r[0]['hz'],read(here/'clock.json')))
    return d['training'],rows

def constructor(tr,te,body):
    # A program is a rule to generate regression algorithms on fresh data.
    # Each builds three nested trends; use the PRESS statistic to choose the fit.
    n=len(tr)
    p,u,span,x=coordinates(tr+te)
    y=((np.array([t['truth']for t in tr])-8)/20-p[:n])/(p[:n]*(1-p[:n]))
    a,b,w,s,trend=body
    v=u+w*(1-u**2)*x[b]
    A=np.column_stack([s*v,.17*x[a],.24*x[b]])
    K=kernel(A,A[:n],1)
    K[:n].flat[::n+1]+=1e-7
    # Exact inverse diagonal by solving for the training identity once.
    inv=np.linalg.inv(K[:n])
    I=inv@y
    base=K[n:]@I
    materials=[np.ones_like(u),x[a],x[b],x['l'],x['h']]
    if trend=='cross':materials.extend([x[a]*x[b],x[a]**2,x[b]**2])
    if trend=='phase':u=v
    models=[]
    for depth in [2,4,6]:
        B=np.column_stack([u**k*z for k in range(depth+1) for z in materials])
        H=inv@B[:n]
        C=np.linalg.solve(B[:n].T@H+np.eye(H.shape[1])*1e-6,H.T)
        beta=C@y
        loo=(I-H@beta)/np.maximum(np.diag(inv)-(H*C.T).sum(1),1.e-8)
        score=abs(loo*p[:n]*(1-p[:n])*span[:n])
        pred=base+(B[n:]-K[n:]@H)@beta
        models.append((float(score.mean()+.02*score.max()),depth,pred))
    _,depth,z=min(models,key=lambda x:x[0])
    return np.clip(8+20*(p[n:]+z*p[n:]*(1-p[n:])),8,28),dict(depth=depth,loss=[t[0]for t in models])
def predicates(te):
    p,u,span,x=coordinates(te)
    # Only public features; no nominal test-cell ID.
    out={'all':np.ones(len(te),bool)}
    for col,val,edges in [('phase',u,[-.55,0,.55]),('span',span-62,[-.5,0,.5]),
                          ('stiff',abs(x['s']),[.5,.8]),('damp',abs(x['d']),[.5,.8]),
                          ('radius',np.maximum(abs(x['s']),abs(x['d'])),[.8])]:
        for k in edges:
            out[f'{col}<{k}']=val<k
            out[f'{col}>={k}']=val>=k
    return out

def dictionary():
    rng=np.random.default_rng(78302)
    return [[str(rng.choice(list('skc'))),str(rng.choice(list('dziv'))),float(rng.choice([0,.035,.075,.125,-.035])),
             float(rng.choice([1,1.6,2.5,3.5,5])),str(rng.choice(['plain','cross','phase']))]for i in range(48)]
def data(d):
    tr,te=unpack(d)
    truth=np.array([r['truth']for c in CELLS for r in d['groups'][c]['rows']])
    y=np.array([t['public'][-1]for t in te])
    state={};logs=[]
    for name,plan in plans().items():
        state[name]=scorestyle(plan,tr,te)[0]
    for i,body in enumerate(dictionary()):
        state[str(i)],trace=constructor(tr,te,body)
        logs.append(trace)
    return dict(pred={k:v.tolist() for k,v in state.items()},truth=truth.tolist(),
                scale=(coordinates(te)[2]/20).tolist(),traces=logs,
                tests={k:v.tolist()for k,v in predicates(te).items()},source=digest(d))
if __name__=='__main__':
    for file in [here/'batch-1.json',here/'batch-2.json',*sorted(folder.glob('dev-*.json'))]:
        start=time.monotonic();rec=data(read(file))
        put(folder/('design-'+file.name),dict(rec,seconds=time.monotonic()-start))
        print(file.name,time.monotonic()-start,flush=True)
