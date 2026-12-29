"""Generate local and global candidates. Retain executable routing programs only."""
from learner import *
from clockfit import calibrate,align

def project(rows,plan):
    p,u,width,x=coordinates(rows)
    return np.column_stack([u*plan['stretch']]+[x[c] for c in plan['axes']])
def kernel(x,z,scale):
    radius=np.sqrt(np.maximum(0.,(x*x).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*x@z.T))*scale
    return (1+radius+radius**2/3)*np.exp(-radius)
def local_fit(plan,rows):
    p,u,w,x=coordinates(rows)
    goal=((np.array([t['truth'] for t in rows])-8)/20-p)/(p*(1-p))
    X=project(rows,plan);K=kernel(X,X,plan['rate'])
    K.flat[::len(X)+1]+=1.e-7
    return dict(points=X.tolist(),coef=np.linalg.solve(K,goal).tolist())
def local_predict(plan,model,rows):
    p=coordinates(rows)[0]
    R=kernel(project(rows,plan),np.array(model['points']),plan['rate'])
    return np.clip(8+20*(p+p*(1-p)*(R@model['coef'])),8,28)
def fit_router(prog,tr):
    g=[];traces=[]
    for body in prog['global']:
        model,info=learn(body,tr);g.append(model);traces.append(info)
    local=[local_fit(p,tr) for p in prog['local']]
    return dict(global_models=g,local=local,training_box=np.array([t['public'][:2] for t in tr]).min(axis=0).tolist(),
                ceiling=np.array([t['public'][:2] for t in tr]).max(axis=0).tolist()),traces
def run_router(plan,fit,te):
    x=np.array([t['public'][:2] for t in te])
    inside=np.all((x>=fit['training_box'])&(x<=fit['ceiling']),axis=1)
    global_pred=np.mean([apply(m,te) for m in fit['global_models']],axis=0)
    local_pred=np.mean([local_predict(k,v,te) for k,v in zip(plan['local'],fit['local'])],axis=0)
    return np.where(inside,local_pred,global_pred)
def assemble():
    start=time.monotonic();db=read(here/'generation/trace.json')['archive']
    ds=[read(root/f'batch-{i}.json') for i in (1,2)]
    trx=read(root/'edges.json')['rows']
    cal=calibrate()
    # Training episodes: two public development samples, no new evaluation rows.
    examples=[]
    for d in ds:
        tr=d['training']+trx
        rows=[]
        for name in ['base','clock','material','both']:
            items=d['groups'][name]['rows']
            rows+=[dict(t,public=x) for t,x in zip(items,align([t['public'] for t in items],items[0]['hz'],cal))]
        examples.append((tr,rows))
    rng=np.random.default_rng(226827)
    order=rng.permutation(96)
    genes=[dict(stretch=float(rng.choice([1.,2.,3.,4.,5.,6.])),rate=float(rng.choice([.1,.25,.4,.7,1.2,1.5])),
            pair=bool(rng.integers(2))) for _ in range(32)]
    book={}
    for branch in ['m2','cut','fresh']:
        # Parallel proposals with a shared instruction sequence. Each comes
        # from the same two-stage ancestry as its global sibling.
        candidates=sorted(db[branch],key=lambda t:t['risk'])[:32]
        logs=[]
        for i,c in enumerate(candidates):
            prog=c['program'];a=prog[0];gene=genes[i]
            axes=a['coords'][:2 if gene['pair'] else 3]
            local=dict(axes=axes,stretch=gene['stretch'],rate=gene['rate'])
            def errors(tr,te):
                sol=apply(learn(prog,tr)[0],te)
                approx=local_predict(local,local_fit(local,tr),te)
                target=np.array([t['truth'] for t in te])
                return [(v-target)*inputs(te)[2]/20 for v in (approx,sol)]
            e=np.array([errors(*ex) for ex in examples])
            logs.append(dict(local=local,program=prog,parent=c['parent'],errors=e.tolist()))
        chosen={};scores={}
        for ix,name in enumerate(['local','global']):
            pool=np.array([t['errors'] for t in logs])[:,:,ix,:].reshape(len(logs),2,4,64)
            vals=pool[:,:,ix*2:ix*2+2]
            selected=[];gates=[]
            for _ in range(4):
                loss=abs(np.stack([np.mean(vals[selected+[i]],axis=0) for i in range(len(logs))]))
                risks=(loss.mean((1,2,3))+.5*loss.mean(3).max((1,2))+.035*loss.max((1,2,3)))
                risks[selected]=np.inf
                best=int(np.argmin(risks));selected.append(best)
                gates.append(dict(slot=best,risk=float(risks[best])))
            chosen[name]=[logs[i]['local' if ix==0 else 'program'] for i in selected]
            scores[name]=gates
        book[branch]=dict(history=scores,program=chosen,archive=[{k:v for k,v in a.items() if k!='errors'} for a in logs])
        put(here/'generation'/(branch+'-route.json'),chosen)
        for tr,te in examples:
            fitted,trace=fit_router(chosen,tr)
            e=abs(run_router(chosen,fitted,te)-[t['truth'] for t in te])*inputs(te)[2]/20
            print(branch,e.reshape(4,64).mean(1),e.reshape(4,64).max(1),flush=True)
    put(here/'generation/policy.json',dict(book=book,seconds=time.monotonic()-start))
if __name__=='__main__':assemble()
