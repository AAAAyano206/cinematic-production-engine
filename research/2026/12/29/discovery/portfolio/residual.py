"""Can residual measurements alone improve a frozen method? Four-fold cross-fit on support."""
from local import *
def panel(x,labels,q,body):
    n=len(x)
    oof=np.empty(n)
    for f in range(4):
        test=np.arange(n)%4==f
        oof[test]=predict(body,x[~test],labels[~test],x[test])[0]
    pred=predict(body,x,labels,q)[0]
    scale=np.ptp(labels)
    z=lang.normalize(np.vstack([x,q]));a,b,u=z.T
    features=dict(a=a,b=b,u=u,y=np.r_[oof,pred]/scale,d=a*b,g=a*u,h=b*u,p=abs(u),v=np.maximum(abs(a),abs(b)))
    return dict(base=pred,features=features,err=oof-labels,scale=scale)
def matrix(feat,code):
    A=[np.ones(len(feat['u']))]
    for term in code:
        A.append(np.prod([feat[k] for k in term],axis=0))
    return np.column_stack(A)
def revise(signal,code,mode):
    err=signal['err'].copy()
    if mode=='disconnected':err[:]=0
    if mode=='shuffle':err=err[np.random.default_rng(193103).permutation(len(err))]
    # Leave the current support out when predicting its own next residual.
    new=dict(signal)
    x=matrix(signal['features'],code['basis'])
    A=x[:len(err)]
    H=np.linalg.solve(A.T@A+code['reg']*np.eye(A.shape[1]),A.T)
    correction=x@(H@err)
    loo=(correction[:len(err)]-np.diag(A@H)*err)/np.maximum(1-np.diag(A@H),1e-8)
    new['err']=err-loo*code['gain']
    new['base']=new['base']-code['gain']*correction[len(err):]
    return new
def proposals(signals,task,turn):
    # Rank interaction monomials by agreement with cross-fitted errors.
    from itertools import combinations_with_replacement
    terms=list(signals[0]['features'])
    atoms=[(k,)for k in terms]+list(combinations_with_replacement(terms,2))
    evidence=[]
    for s in signals[task::4]:
        A=matrix(s['features'],atoms)[:48,1:]
        evidence.append(abs(A.T@s['err'])/(np.linalg.norm(A,axis=0)+1e-10))
    idx=np.argsort(-np.mean(evidence,axis=0))
    out=[]
    for j in range(12):
        start=(j//3)*2
        active=[list(atoms[i])for i in idx[start:start+(1,3,6,10)[j//3]]]
        out.append(dict(basis=active,reg=[.2,2.,10.][j%3],gain=[.15,.35,.65][j%3]))
    return out
def risk(signals,goals):
    v=np.stack([(np.repeat(t['base'].reshape(2,64),2,axis=0)-goal)/t['scale']for t,goal in zip(signals,goals)])
    a,b,c=loss(v)
    return dict(score=quality(c,b),means=a.tolist(),worst=b.tolist())
def run():
    p=read(home/'localized.json')['root'];root=json.dumps(p,sort_keys=True)
    inputs_=[source(i,root) for i in range(16)]
    states=[panel(x,y,q,p)for x,y,q,_ in inputs_]
    goals=[r['truth']for r in corpus()];log=[];miss=0;tested=set()
    for generation in range(6):
        start=risk(states,goals)
        subject=next(int(k)for k in np.argsort(-np.array(start['means'])) if int(k) not in tested)
        candidates=proposals(states,subject,generation)
        evaluated=[]
        for code in candidates:
            arms={m:risk([revise(s,code,m)for s in states],goals)for m in ('live','shuffle','disconnected')}
            q=arms['live']
            ok=(q['score']<start['score']-.02 and q['score']<arms['shuffle']['score']-.02 and
                np.all(np.array(q['means'])<=start['means'])and np.all(np.array(q['worst'])<=start['worst']))
            evaluated.append(dict(code=code,metrics=arms,accept=bool(ok)))
        best=min(evaluated,key=lambda t:(not t['accept'],t['metrics']['live']['score']))
        log.append(dict(subject=SOURCE[subject],start=start,options=evaluated,chosen=best))
        print(SOURCE[subject],best['accept'],best['metrics']['live']['score']-start['score'],flush=True)
        if best['accept']:
            states=[revise(s,best['code'],'live')for s in states];miss=0;tested.clear()
        else:miss+=1;tested.add(subject)
        if miss>=2:break
    return log
if __name__=='__main__':
    t=time.monotonic();log=run()
    write(home/'residual.json',dict(log=log,seconds=time.monotonic()-t))
