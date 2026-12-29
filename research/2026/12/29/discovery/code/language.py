"""Small typed expression language: rules generate predictor programs on fresh support."""
from design import np,ensure,digest
from itertools import combinations_with_replacement
def normalize(x):
    return (x-[1.,1.,.5])*[5.,5.,2.]
def node(op,*args):return [op,*args]
def render(t):
    if isinstance(t,int):return 'xyz'[t]
    op,*args=t
    return op+'('+','.join(map(render,args))+')'
def execute(t,X):
    if isinstance(t,int):
        ensure(t in (0,1,2),'variable')
        return X[:,t]
    op,*args=t
    a=execute(args[0],X)
    if op=='mul':return a*execute(args[1],X)
    if op=='diff':return a-execute(args[1],X)
    if op=='inv':return a/(1+.2*a)
    if op=='bend':return np.maximum(a,0)
    if op=='square':return a*a
    if op=='root':return np.sqrt(np.maximum(.01,1+a*.45))-1
    raise ValueError(op)
def gen(rule,X,y):
    # Interpret instructions that WRITE new feature trees from training data.
    centered=X-X.mean(0);Y=y-y.mean()
    order=np.argsort(-abs(centered.T@Y)/(np.linalg.norm(centered,axis=0)+1e-12),kind='stable').tolist()
    A=np.column_stack([np.ones(len(X)),X])
    res=Y-A@np.linalg.lstsq(A,Y,rcond=None)[0]
    ranking=[];blocks=[];features=order[:]
    for instruction in rule:
        op=instruction['op']
        domain=features[-6:]
        if op in ('diff','mul'):
            candidates=[node(op,a,b) for a,b in combinations_with_replacement(domain,2) if a!=b or op=='mul']
        else:candidates=[node(op,a) for a in domain]
        candidates=[t for t in candidates if t not in features]
        if not candidates:continue
        Z=np.column_stack([execute(t,X) for t in candidates])
        Z-=Z.mean(0)
        s=abs(Z.T@(res if instruction['criterion']=='residual' else Y))/(np.linalg.norm(Z,axis=0)+1e-12)
        best=int(np.argmax(s));features.append(candidates[best])
        ranking.append([render(t) for t in candidates])
        blocks.append((instruction['link'],features[-1]))
        col=Z[:,best]
        res-=col*(col@res)/(col@col+1e-7)
    return order,blocks,ranking
def distances(A,B):
    return np.maximum(0,(A*A).sum(1)[:,None]+(B*B).sum(1)[None,:]-2*A@B.T)
def kernel(A,B,kind):
    r=distances(A,B)
    if kind=='smooth':return np.exp(-r*.5)
    if kind=='rational':return 1/(1+r*.5)
    r=np.sqrt(5*r)
    return (1+r+r*r/3)*np.exp(-r)
def fit(program,x,y,q):
    X=normalize(np.vstack((x,q)));n=len(x);mu=y.mean()
    order,blocks,ranking=gen(program['code'],X[:n],y)
    main=order[0]
    width=np.ones(3)
    for ins in program['code']:
        if ins['link']=='focus':width[order[1:]]*=.43
        if ins['link']=='stretch':width[main]*=1.9
    Z=X*width
    trend=np.column_stack([np.ones(len(X)),X])
    for link,t in blocks:
        a=execute(t,X)
        if link in ('focus','trend'):trend=np.column_stack([trend,a])
        if link in ('embed','stretch'):Z=np.column_stack([Z,a*.45])
    trials=[]
    # The held point only receives predictions. No query label or task id.
    for scale in [.33,.82,1.65]:
        kind=program['kind']
        C=kernel(Z*scale,Z[:n]*scale,kind)+trend@trend[:n].T
        K=C[:n]+np.eye(n)*2e-7
        inv=np.linalg.inv(K);weights=inv@(y-mu)
        cv=abs(weights/np.diag(inv))
        pred=mu+C[n:]@weights
        uncertainty=np.maximum(0,1+(trend[n:]**2).sum(1)-((C[n:]@inv)*C[n:]).sum(1))
        trials.append((float(cv.mean()+.05*cv.max()),pred,uncertainty))
    winner=int(np.argmin([t[0] for t in trials]))
    _,guess,var=trials[winner]
    return guess,var,np.std([t[1]for t in trials],axis=0),dict(order=order,blocks=blocks,
        generated=ranking,loss=[t[0]for t in trials],winner=winner)
def select(program,x,y,pool,count):
    # No target or simulator handle in this function.
    _,var,gap,log=fit(program,x,y,pool)
    signals={'variance':np.sqrt(var),'disagreement':gap,'spread':np.sqrt(distances(normalize(pool),normalize(x)).min(1)),
             'material':np.max(abs(normalize(pool)[:,:2]),axis=1),'force':abs(normalize(pool)[:,2])}
    priority=np.ones(len(pool))
    for name in program['ask']:
        z=signals[name];priority*=.2+z/(z.mean()+1e-12)
    selected=[];penalty=np.ones(len(pool))
    for j in range(count):
        k=int(np.argmax(priority*penalty));selected.append(k)
        penalty=np.minimum(penalty,distances(normalize(pool),normalize(pool[[k]]))[:,0]**.5)
        penalty[selected]=-1.
    ensure(len(set(selected))==count,'repeated purchase')
    return selected,log
