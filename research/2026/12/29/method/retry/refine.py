"""Mutate the rule producing a local kernel using the measured response surface.
Use a matched archive permutation and a complete reset to measure inheritance."""
from router import *
def axes(x,z):
    p,u,s,b=coordinates(x)
    t=u.copy()
    for name,factor in z['warps']:
        t+=factor*b[name]*(1-u*u)
    if z['domain']=='left':t+=(s-62)*p/31
    if z['domain']=='radius':t+=np.arcsin(np.clip(u,-1,1))*.35
    return np.column_stack([t*z['stretch']]+[b[c]*q for c,q in zip(z['axes'],z['metric'])])
def fit_k(z,rows):
    p=coordinates(rows)[0]
    X=axes(rows,z)
    target=((np.array([t['truth']for t in rows])-8)/20-p)/(p*(1-p))
    K=kernel(X,X,z['rate']);K.flat[::len(X)+1]+=1e-7
    return dict(points=X.tolist(),coef=np.linalg.solve(K,target).tolist())
def apply_k(z,model,rows):
    X=axes(rows,z);p=coordinates(rows)[0]
    return np.clip(8+20*(p+p*(1-p)*(kernel(X,np.array(model['points']),z['rate'])@model['coef'])),8,28)
def evaluate(plan,examples):
    return np.stack([((apply_k(plan,fit_k(plan,tr),te)-goal)*scale).reshape(2,-1) for tr,te,goal,scale in examples])
def loss(e):
    a=abs(e)
    return float(a.mean()+.25*a.mean(axis=-1).max()+.02*a.max())
def assemble():
    clock=time.monotonic()
    examples=[]
    for i in (1,2):
        d=read(root/f'batch-{i}.json')
        tr=d['training']+read(root/'edges.json')['rows']
        te=[]
        for c in ['base','clock']:
            items=d['groups'][c]['rows']
            src=align([t['public']for t in items],items[0]['hz'],calibrate())
            te.extend([dict(t,public=k) for t,k in zip(items,src)])
        examples.append((tr,te,np.array([t['truth']for t in te]),inputs(te)[2]/20))
    rng=np.random.default_rng(501297)
    pick=lambda x:x[rng.integers(len(x))]
    def seed():
        return dict(axes=[pick('sck'),pick('dvifz'),pick('lwrh')],stretch=pick([1.,2.,3.,4.,6.,9.]),
                    rate=pick([.1,.25,.5,1.,2.]),warps=[],metric=[1.,1.,1.],domain=pick(['pure','radius','left']))
    def record(plan):
        e=evaluate(plan,examples)
        return dict(body=plan,loss=loss(e),errors=e.tolist())
    # No blind input. Use a score-to-program update, not manually nominated parents.
    state=here/'generation';n=64
    put(state/'kernel-initial.json',[record(seed()) for i in range(n)])
    prior=read(state/'kernel-initial.json')
    elite=sorted(prior,key=lambda t:t['loss'])[:8];random_order=rng.permutation(n)
    books={k:[]for k in ['m2','cut','fresh']}
    for i in range(n):
        channel=pick('sdzlfwv');strength=pick([-.25,-.10,-.035,.035,.1,.25])
        rate=pick([.25,.6,1.,1.4,2.]);stretch=pick([.5,1.,1.25,1.6,2.])
        metric=[pick([.2,.7,1.,1.5]) for j in range(3)]
        for k,parent in [('m2',elite[i%8]),('cut',prior[random_order[i]]),('fresh',None)]:
            base=parent['body'] if parent else seed()
            # Use training-material coverage to propose interaction masks.
            child=dict(base,warps=[[channel,strength]],rate=base['rate']*rate,
                       stretch=base['stretch']*stretch,metric=metric)
            books[k].append(dict(record(child),parent=digest(base)))
    report={}
    for name,items in books.items():
        scores=np.array([v['errors'] for v in items]);selected=[]
        for i in range(4):
            objective=[loss(scores[selected+[j]].mean(0)) if j not in selected else np.inf for j in range(n)]
            selected.append(int(np.argmin(objective)))
        report[name]=dict(slots=selected,trials=[{k:v for k,v in t.items() if k!='errors'} for t in items])
        print(name,abs(scores[selected].mean(0)).mean(-1),flush=True)
        put(state/(name+'-local.json'),[items[j]['body'] for j in selected])
    put(state/'kernel-log.json',dict(results=report,seconds=time.monotonic()-clock))
if __name__=='__main__':assemble()
