"""Only coordinates and paid observations enter this module."""
import numpy as np
from lab import GROUPS,ensure
import baselines
from language import distances,normalize,kernel

def standard(z):
    return (z-z.mean(0))/np.maximum(z.std(0),1e-9)

def basis(z):
    a,b,c=z.T
    return np.column_stack([np.ones(len(a)),a,b,c,a*b,a*c,b*c,a*a,b*b,c*c])

def profile(x,y):
    X=normalize(x)
    b=basis(X)
    def loss(A):
        w=np.linalg.lstsq(A,y,rcond=None)[0]
        return np.linalg.norm(y-A@w)/(np.linalg.norm(y-y.mean())+1e-12)
    return np.array([loss(b[:,:4]),loss(b),abs(standard(X).T@standard(y)/len(y))[2]])

def choose(program,x,y):
    # Estimate information from a learned partition without seeing any channel.
    p=profile(x,y)
    rule=program['route']
    return program['pairs'][int(p[rule[0]]>rule[1])]

def signal(z,yn):
    a=standard(z)
    col=np.argmax(abs(a.T@yn))
    return a[:,col]

def expr(t,fields):
    if isinstance(t,str):return fields[t]
    op,left,right=t
    a,b=expr(left,fields),expr(right,fields)
    if op=='mix':return (a+b)/2
    if op=='cross':return a*b
    if op=='edge':return abs(a-b)
    if op=='bend':return np.maximum(0,a)*b
    raise ValueError(op)

def fields(x,y,s,q):
    # Distill the support channels to functions of the three known inputs.
    X=normalize(np.vstack([x,q]))
    B=basis(X)
    n=len(x)
    fit=np.linalg.solve(B[:n].T@B[:n]+.01*np.eye(B.shape[1]),B[:n].T)
    v=standard(y)
    u=np.column_stack([signal(c,v) for c in s])
    a,b=B@(fit@u[:,0]),B@(fit@u[:,1])
    return dict(a=a,b=b,u=X[:,0],v=X[:,1],w=X[:,2],
                r=B@(fit@abs(v-B[:n]@(fit@v))),d=B@(fit@v))

def acquire(program,x,y,s,pool):
    f=fields(x,y,s,pool)
    priority=abs(expr(program['query'],f)[len(x):])
    priority=.65+np.minimum(3,priority/(priority.mean()+1e-9))
    P=normalize(pool)
    dist=distances(P,normalize(x)).min(1)
    out=[]
    for _ in range(24):
        j=int(np.argmax(priority*dist))
        out.append(j)
        dist=np.minimum(dist,distances(P,P[[j]]).ravel())
        dist[out]=-1
    return out

def estimate(program,x,y,s,q):
    X=normalize(np.vstack([x,q]))
    n=len(x)
    # Each rule emits a new set of columns. Local baseline has no learned columns.
    Z=X*np.array([.32,.32,1.])
    if program:
        f=fields(x,y,s,q)
        for tree in program['emit']:
            col=expr(tree,f)
            col=(col-col[:n].mean())/max(.05,col[:n].std())
            Z=np.column_stack([Z,.32*np.clip(col,-5,5)])
    trend=basis(X)[:,:4]
    trials=[]
    kinds=program['kernels'] if program else ['rational','smooth']
    for k in kinds:
        for scale in [.38,1.1]:
            C=kernel(Z*scale,Z[:n]*scale,k)+trend@trend[:n].T
            inv=np.linalg.inv(C[:n]+np.eye(n)*1.e-7)
            w=inv@(y-y.mean())
            loo=abs(w/np.diag(inv))
            trials.append((loo.mean()+.08*loo.max(),y.mean()+C[n:]@w))
    return min(trials,key=lambda a:a[0])[1]

def predict(program,x,y,s,q,shuffle=False):
    # Compare local and transferred models on held support rows only.
    # Stress folds mimic normal and material-edge queries separately.
    local=estimate(None,x,y,None,q)
    def fold(channel):return [np.roll(c,7,axis=0)for c in channel] if shuffle else channel
    transferred=estimate(program,x,y,fold(s),q)
    folds=[np.arange(i,len(x),4) for i in range(4)]
    for j in (0,1):
        order=x[:,j].argsort()
        folds.extend([order[:8],order[-8:]])
    gains=[]
    for test in folds:
        train=np.ones(len(x),bool)
        train[test]=False
        v=estimate(None,x[train],y[train],None,x[test])
        w=estimate(program,x[train],y[train],fold([a[train]for a in s]),x[test])
        a,b=abs(v-y[test]),abs(w-y[test])
        gains.append([(a.mean()-b.mean())/(a.mean()+1e-10),
                      (a.max()-b.max())/(a.max()+1e-10)])
    gains=np.array(gains).reshape(2,4,2)
    gate=(np.median(gains[:,:,0],axis=1)>.05)&(gains[:,:,1].mean(1)>0)
    region=(abs(normalize(q)[:,:2]).max(1)>1).astype(int)
    return dict(local=local,raw=transferred,guard=np.where(gate[region],transferred,local),
                gate=gate.tolist(),checks=gains.tolist())

def sensors(channels,data,mode):
    if mode=='peak':return [data['peak']]*2
    s=[data[k] for k in channels]
    if mode=='shuffle':return [np.roll(c,7,axis=0) for c in s]
    return s

def select(program,x,data,pool,mode):
    y=data['peak'][:,0]
    pair=choose(program,x,y)
    if mode=='static':pair=['duration','impulse']
    if mode=='peak':pair=[]
    if mode in ('passive','fixed'):idx=list(range(24))
    elif mode=='classic':idx=baselines.acquire(x,y,pool,24).tolist()
    else:idx=acquire(program,x,y,sensors(pair,data,mode),pool)
    return pair,idx

def execute(program,x,data,pair,q,mode):
    y=data['peak'][:,0]
    if mode in ('fixed','classic'):
        fn=baselines.predict if mode=='fixed' else baselines.strong
        return dict(guard=fn(x,y,q))
    return predict(program,x,y,sensors(pair,data,'full' if mode=='shuffle' else mode),q,mode=='shuffle')
