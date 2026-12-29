"""Bounded generator programs. Predictors cannot see meta-validation or test labels."""
import itertools, json, hashlib
import numpy as np

def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,allow_nan=False).encode()).hexdigest()

def inputs(rows):
    x=np.array([r['public'] for r in rows],float)
    a,b,l,h,y=x.T
    if not np.isfinite(x).all() or np.any(l-h<1e-6):raise ValueError('bracket')
    p=np.clip((y-l)/(h-l),0,1)
    return p,np.array([p*2-1,4*(a-1),4*(b-1),(l-110)/10,(h-48)/10]).T,(l-h)

def block(x,axis,op,knot):
    z=x[:,axis]-knot
    if op=='bump':return np.exp(-18*z*z)
    if op=='cube':return np.maximum(z,0)**3
    if op=='slope':return z
    if op=='fold':return abs(z)
    if op=='hinge':return np.maximum(z,0)
    if op=='curvature':return z*z
    if op=='tail':return z*abs(z)
    if op=='soft':return z/np.sqrt(z*z+.12)
    if op=='step':return (z>0).astype(float)
    raise ValueError(op)

def extend(m,z,how):
    if how=='local':return np.column_stack((m,z,z*z,z**3))
    if how=='interact':return np.column_stack((m,m*z[:,None]))
    if how=='add':return np.column_stack((m,z))
    if how=='gate':return np.column_stack((m,z,m[:,1:]*z[:,None]**2))
    raise ValueError(how)

def solve(m,y):
    # Diagonal of hat matrix for analytic leave-one-out scores.
    z=np.linalg.solve(m.T@m+np.eye(m.shape[1])*1.e-5,m.T)
    w=z@y
    return w,(y-m@w)/np.maximum(1.-np.sum(m*z.T,axis=1),1.e-7)

def start(x,axes):
    return np.column_stack((np.ones(len(x)),x[:,axes]))

def predict(record,rows):
    p,x,_=inputs(rows)
    m=start(x,record['axes'])
    for a,op,k,how in record['actions']:
        m=extend(m,block(x,a,op,k),how)
    return np.clip(8+20*(p+p*(1-p)*(m@np.array(record['w']))),8,28)

# These are instructions on a training set and a stream of predictor states.
# No fitted coefficients, selected input dimensions or data knots in the method.
def fit(program,rows,trace=False):
    p,x,span=inputs(rows);e=p*(1-p)
    goal=(np.array([r['truth'] for r in rows])-8)/20-p
    candidates=[];history=[]
    init=[list(sub) for n in [1,2,3,4] for sub in itertools.combinations(range(1,5),n)]
    for i,sub in enumerate(init[:11]+[init[-1]]):
        axes=[0]+sub
        rec=dict(axes=axes,actions=[])
        m=start(x,axes)
        for layer in program:
            _,res=solve(m*e[:,None],goal)
            err=res*span
            # Localize remaining error before each rewrite. Candidate-specific.
            signal={'signed':err,'squared':err**2,'tail':np.sign(err)*err**2,
                    'absolute':abs(err)}[layer['signal']]
            options=[]
            for axis in range(5):
                v=x[:,axis]
                knots={'mid':[0.],'median':[np.median(v)],'tail':[v[np.argmax(abs(err))]],
                       'scan':np.quantile(v,[.15,.35,.5,.65,.85])}[layer['knots']]
                for k in knots:
                    z=block(x,axis,layer['op'],float(k))
                    u=extend(m,z,layer['branch'])[:,m.shape[1]:]*e[:,None]
                    # Compute residual affinity of the proposed interaction.
                    if layer['rank'] in ('partial','reduce'):
                        base=m*e[:,None]
                        u-=base@np.linalg.lstsq(base,u,rcond=1e-7)[0]
                    effect=abs(signal@u)/(np.linalg.norm(u,axis=0)+1e-7)
                    if layer['rank']=='reduce':
                        # Evaluate conditional reduction in residual energy.
                        gram=u.T@u+1.e-5*np.eye(u.shape[1])
                        v0=u.T@signal
                        effect=np.array([v0@np.linalg.solve(gram,v0)])
                    options.append((float(effect.max()),axis,float(k)))
            options.sort(reverse=True)
            _,axis,k=options[(i%3 if layer['route']=='spread' else 0)]
            action=[axis,layer['op'],k,layer['branch']]
            rec['actions'].append(action)
            m=extend(m,block(x,*action[:3]),action[3])
        w,err=solve(m*e[:,None],goal)
        loss=abs(err*span)
        select=program[-1]['select'] if program else 'tail'
        score={'tail':loss.mean()+.12*loss.max(),'rms':np.sqrt((loss**2).mean()),
               'risk':np.quantile(loss,.9)+.15*loss.max(),'bulk':np.mean(loss)}[select]
        rec['w']=w.tolist()
        candidates.append(rec)
        history.append(dict(axes=axes,actions=rec['actions'],score=float(score),width=len(w)))
    winner=min(range(len(history)),key=lambda i:history[i]['score'])
    return candidates[winner],dict(winner=winner,candidates=history)

def mutations(seed,count):
    rng=np.random.default_rng(seed)
    fields=dict(signal=['signed','squared','absolute','tail'],op=['slope','fold','hinge','curvature','tail','soft','step','bump','cube'],
                knots=['mid','median','tail','scan'],rank=['partial','direct','reduce'],route=['spread','best'],branch=['add','interact','gate','local'],select=['tail','rms','risk','bulk'])
    out=[]
    while len(out)<count:
        item={k:str(rng.choice(v)) for k,v in fields.items()}
        if item not in out:out.append(item)
    return out
