"""Two-stage synthesis. Instructions act on a stream of regression problems.
Every invocation starts without fitted weights, boundaries or chosen axes."""
import json,time,itertools,sys
import numpy as np
from data import root,put
from method import inputs,solve,digest,fit,predict
def read(p):return json.loads(p.read_bytes())
def objective(e):
    return float(e.mean()+.18*np.quantile(e,.95)+.09*e.max())
def assemble(x,axis,cols,curve,cross):
    z=x[:,axis]
    base=np.column_stack([np.ones(len(x))]+[x[:,i] for i in cols]+[x[:,i]*x[:,j] for i,j in cross])
    a=np.column_stack([np.ones(len(z))]+[z**i for i in range(1,curve['power']+1)]+
                      [np.maximum(0,z-k)**curve['spline'] for k in curve['knots']])
    return (base[:,:,None]*a[:,None,:]).reshape(len(z),-1)
def choose(loss,how):
    if how=='rms':return float(np.sqrt(np.mean(loss**2)))
    if how=='worst':return float(loss.mean()+.14*loss.max())
    if how=='mix':return objective(loss)
    if how=='bulk':return float(np.mean(loss))
    raise ValueError(how)
def transform(x,a):
    if not a:return x
    u,s,d,l,h=x.T
    k,c=1+s/4,1+d/4
    # Independent changes of physical coordinates. Coefficients remain train-only.
    v={'s':s,'d':d,'l':l,'h':h,'compliance':4*(1-1/k),
       'viscous':4*(1-1/c),'ratio':2*(c/k-1),'zeta':3*(c/np.sqrt(k)-1),
       'span':10*(l-h),'load':(h*10+48)*k/10-4.8,'ratioLH':(l*10+110)/(h*10+48)-2.3,
       'coupled':2*(c*k-1),'root':8*(np.sqrt(k)-1)}
    return np.column_stack([u]+[v[q] for q in a])
def estimate(rec,rows):
    if 'axis' not in rec:return predict(rec,rows)
    p,x,_=inputs(rows)
    x=transform(x,rec.get('coordinates'))
    a=assemble(x,rec['axis'],rec['cols'],rec['curve'],rec['cross'])
    return np.clip(8+20*(p+p*(1-p)*(a@rec['weights'])),8,28)
def generate(program,train):
    if not program:return fit([],train)
    p,x,span=inputs(train)
    y=(np.array([r['truth'] for r in train])-8)/20-p
    w=p*(1-p)
    front=dict(program[0])
    if len(program)>1:
        action=program[1];op=action['rewrite'];donor=action['graft']
        if op=='refine':
            front['power']=min(8,front['power']+2)
            front['quantiles']=sorted(set(front['quantiles']+donor['quantiles']))
        if op=='rebin':
            front['quantiles']=donor['quantiles']
            front['spline']=donor['spline']
        if op=='deep':
            front['power']=min(9,front['power']+donor['power'])
        if op=='splice':
            front['select']=donor['select']
            front['quantiles']=sorted(set(front['quantiles']+donor['quantiles']))

    x=transform(x,front['coordinates'])
    # The response chooses the primary split variable at fit time.

    # Conditional split search removes the best global linear trend first.
    design=w[:,None]*np.column_stack((np.ones(len(x)),x))
    _,residual=solve(design,y)
    scores=[]
    for j in range(5):
        z=x[:,j,None]
        aug=np.column_stack((design,design*z,design*z*z,design*z*z*z))
        _,eps=solve(aug,y)
        scores.append(choose(abs(eps*span)* (1+abs(residual*span) if front['focus']=='tails' else 1),front['select']))
    axis=int(np.argmin(scores))
    rest=[i for i in range(5) if i!=axis]
    knots=np.quantile(x[:,axis],front['quantiles']).tolist() if front['quantiles'] else []
    curve=dict(power=front['power'],knots=knots,spline=front['spline'])
    # Twelve proposals, including conditioned subsets and full context.
    sets=[list(a) for k in (1,2,3,4) for a in itertools.combinations(rest,k)]
    sets=sets[:7]+sets[-5:]
    records=[];audit=[]
    for cols in sets:
        cross=[]
        mat=assemble(x,axis,cols,curve,cross)*w[:,None]
        beta,err=solve(mat,y)
        if len(program)>1:
            ins=program[1]
            # Scores and emitted interactions are conditioned on the parent's mistakes.
            s=err*span
            if ins['diagnose']=='tail':s=s*abs(s)
            if ins['diagnose']=='spread':s=abs(s)-abs(s).mean()
            channels=[]
            for i,j in itertools.combinations_with_replacement(cols,2):
                if ins['pairs']=='distinct' and i==j:continue
                if ins['pairs']=='squares' and i!=j:continue
                v=x[:,i]*x[:,j]
                joint=w[:,None]*v[:,None]*np.column_stack([x[:,axis]**k for k in range(4)])
                if ins['rank']=='partial':
                    joint-=mat@np.linalg.solve(mat.T@mat+np.eye(mat.shape[1])*1e-5,mat.T@joint)
                value=abs(s@joint)/(np.linalg.norm(joint,axis=0)+1e-9)
                channels.append((float(max(value)),i,j))
            channels.sort(reverse=True)
            cross=[[i,j] for _,i,j in channels[:ins['limit']]]
            mat=assemble(x,axis,cols,curve,cross)*w[:,None]
            beta,err=solve(mat,y)
        record=dict(coordinates=front['coordinates'],axis=axis,cols=cols,curve=curve,cross=cross)
        audit.append(dict(**record,score=choose(abs(err*span),program[-1]['select'])))
        records.append(dict(**record,weights=beta.tolist()))
    i=min(range(len(records)),key=lambda j:audit[j]['score'])
    return records[i],dict(winner=i,candidates=audit)
def space(seed,n):
    rng=np.random.default_rng(seed)
    def draw(seq):return seq[int(rng.integers(len(seq)))]
    def node():
        k=draw([0,1,2,3,4])
        return dict(coordinates=[draw(['s','compliance','root']),draw(['d','viscous','ratio','zeta','coupled']),
                    draw(['l','span','load','ratioLH']), 'h'],power=draw([1,2,3,4,5,6]),quantiles=np.linspace(0,1,k+2)[1:-1].tolist(),
                    spline=draw([1,2,3]),focus=draw(['all','tails']),select=draw(['rms','worst','mix','bulk']))
    def meta():
        return dict(diagnose=draw(['tail','signed','spread']),pairs=draw(['all','squares','distinct']),
                    rank=draw(['partial','direct']),limit=draw([1,2,3,4,6,8]),select=draw(['rms','worst','mix','bulk']))
    return [node() for _ in range(n)],[meta() for _ in range(n)],[node() for _ in range(n)]
def search(path,seed=42073,n=128):
    start=time.monotonic()
    x=read(root/'edges.json')['rows']; base=read(root/'dev.json')['rows']; border=read(root/'collar.json')['rows']
    # Paired evaluations of both mechanisms on the same two training splits.
    folds=[(x,base+border),(base[:384],x+border)]
    def check(program):
        metrics=[];streams=[]
        for train,valid in folds:
            model,trace=generate(program,train)
            yhat=estimate(model,valid)
            e=abs(yhat-[t['truth'] for t in valid])*inputs(valid)[2]/20
            streams.append(digest(trace))
            for values in (e[:-len(border)],e[-len(border):]):
                metrics.append(dict(mean=float(values.mean()),worst=float(values.max()),hits=int(sum(values<=1)),loss=objective(values)))
        return dict(program=program,loss=float(np.mean([a['loss'] for a in metrics])),groups=metrics,trace=streams)
    rootrow=check([])
    put(path/'m0.json',[])
    records=dict(m0=rootrow)
    pool,edits,fresh=space(seed,n)
    # Use a scored archive, so a poor parent cannot erase a useful search strategy.
    # Each child retains its explicit generating parent; parent choice never sees blind rows.
    rng=np.random.default_rng(seed+99)
    changes=[]
    for j in range(n):
        edit=dict(edits[j])
        edit['rewrite']=str(rng.choice(['refine','splice','repeat','deep','rebin']))
        edit['graft']=fresh[(j+13)%n]
        changes.append(edit)
    for name in ('m1','m2','cut'):
        if name=='m1':programs=[[a] for a in pool]
        elif name=='m2':
            parent_archive=sorted([t for t in read(path/'parents.json') if t['ok']],key=lambda x:x['loss'])[:8]
            if not parent_archive:raise ValueError('no qualified parent')
            programs=[parent_archive[i%len(parent_archive)]['program']+[b] for i,b in enumerate(changes)]
        else:programs=[[a,b] for a,b in zip(fresh,changes)]
        trials=[check(prog) for prog in programs]
        parent=rootrow
        for item in trials:
            if name=='m2':
                parent=next(p for p in parent_archive if p['program']==item['program'][:1])
            item['ok']=all(a['mean']<=.98*b['mean'] and a['worst']<=b['worst'] and a['hits']>=b['hits']
                           for a,b in zip(item['groups'],parent['groups']))
        chosen=min(trials,key=lambda d:(not d['ok'],d['loss']))
        records[name]=dict(attempts=trials,selected=chosen)
        if name=='m1':put(path/'parents.json',trials)
        elif name=='m2':
            put(path/'ancestor.json',chosen['program'][:1])
        put(path/(name+'.json'),chosen['program'])
        print(name,chosen['ok'],chosen['program'],[[round(x['mean'],3),round(x['worst'],3)] for x in chosen['groups']],flush=True)
    put(path/'search.json',dict(**records,seed=seed,width=n,seconds=time.monotonic()-start))
if __name__=='__main__':search(root/'work-7')
