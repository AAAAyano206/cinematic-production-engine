"""An archive of editable generator programs. No transferred predictor state."""
import itertools,json,time
import numpy as np
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'code'))
from method import inputs,fit,predict,digest
from data import put
def read(f):return json.loads(f.read_text())
def coordinates(rows):
    p,x,span=inputs(rows)
    s,d,l,h=x[:,1:].T
    a,b=s/4+1,d/4+1
    return p,x[:,0],span,dict(s=s,d=d,l=l,h=h,c=4*(1-1/a),v=4*(1-1/b),z=(b/np.sqrt(a)-1)*3,
        f=4*(a*b-1),r=(110+l*10)/(48+h*10)-2,w=span-62,g=(s+d)/2,k=8*(np.sqrt(a)-1),i=2*(b/a-1))
def make(z,program,job):
    p,u,span,bank=z
    cols=job['cols']
    x=[bank[col] for col in cols]
    A=[np.ones_like(u),*x]
    a=program[0]
    if len(program)>1:
        b=program[1]
        for i,j in job['pairs']:
            A.append(x[i]*x[j])
    hinge=a['hinge']
    z0=p*2-1
    # Shape and endpoints can use distinct coordinates. No dependence on the clock label.
    if a['warp']=='left':z0=p*span/31-1
    if a['warp']=='balanced':z0=p*2*span/(.5*span+31)-1
    if a['warp']=='sqrt':z0=2*np.sqrt(p)-1
    if a['warp']=='endpoint':z0=np.arcsin(np.clip(u,-1,1))*2/np.pi
    U=[z0**i for i in range(a['power']+1)]
    U.extend(np.maximum(0,z0-k)**hinge for k in job['knots'])
    D=np.column_stack(U)
    X=(np.column_stack(A)[:,:,None]*D[:,None,:]).reshape(len(p),-1)
    return X*(p*(1-p))[:,None]
def ridge(X,y,lam):
    S=X.T@X
    S.flat[::1+len(S)]+=lam
    h=np.linalg.solve(S,X.T)
    coef=h@y
    return coef,(X@coef-y)/np.maximum(1-(X*h.T).sum(1),1e-5)
def learn(program,tr):
    if not program:return fit([],tr)
    a=program[0];z=coordinates(tr);p,u,span,bank=z
    target=(np.array([r['truth'] for r in tr])-8)/20-p
    # Rank inputs by their contribution to held-row residuals of a common shape model.
    knots=np.quantile(u,np.linspace(0,1,a['nodes']+2)[1:-1]).tolist()
    start=dict(cols=[],knots=knots,pairs=[])
    X=make(z,program,start)
    _,res=ridge(X,target,a['ridge'])
    signal=res*span
    if a['signal']=='tail':signal*=abs(signal)
    scores=[]
    for k,v in bank.items():
        col=X*v[:,None]
        scores.append((float(np.max(abs(signal@col)/(np.linalg.norm(col,axis=0)+1e-9))),k))
    ranks=[k for s,k in sorted(scores,reverse=True)]
    templates=[a['coords'][:]]
    for j in range(1,12):
        active=a['coords'][:]
        add=[k for k in ranks if k not in active]
        if j<=4:active[j-1]=add[(j-1)%2]
        elif j<=8:active.append(add[j-5])
        else:active=[k for i,k in enumerate(active) if i!=j-9]
        templates.append(active)
    hist=[];models=[]
    for cols in templates:
        rec=dict(cols=cols,knots=knots,pairs=[])
        X=make(z,program,rec)
        coef,err=ridge(X,target,a['ridge'])
        if len(program)>1:
            b=program[1]
            err=err*span
            if b['focus']=='tail':err=err*abs(err)
            if b['focus']=='edge':err*=1+abs(bank['s'])+abs(bank['d'])
            opts=[]
            for i,j in itertools.combinations_with_replacement(range(len(cols)),2):
                if i==j and not b['diag']:continue
                basis=bank[cols[i]]*bank[cols[j]]
                M=np.column_stack([basis*v for v in [u*0+1,u,u*u,u**3]])*(p*(1-p))[:,None]
                val=np.abs(err@M)/(np.linalg.norm(M,axis=0)+1e-10)
                opts.append((float(val.max()),i,j))
            rec['pairs']=[[i,j] for _,i,j in sorted(opts,reverse=True)[:b['width']]]
            if b['repair']=='split':
                # Add new spline branches at the high loss quantiles, using training only.
                order=np.argsort(u);cs=np.cumsum(abs(err[order]));cs/=max(cs[-1],1e-9)
                rec['knots']=sorted(set(knots+np.interp([.2,.4,.6,.8],cs,u[order]).tolist()))
            elif b['repair']=='refine':
                rec['knots']=sorted(set(knots+[-.75,-.25,.25,.75]))
            X=make(z,program,rec)
            coef,err=ridge(X,target,b['ridge'])
        loss=abs(err*span)
        rule=program[-1]['sort']
        score={'mean':loss.mean(),'rms':np.sqrt(np.mean(loss**2)),'tail':loss.mean()+.07*loss.max(),
               'edge':np.mean(loss*(1+abs(bank['s'])+abs(bank['d'])))}[rule]
        hist.append(dict(**rec,score=float(score)));models.append(dict(**rec,weights=coef.tolist()))
    i=min(range(12),key=lambda j:hist[j]['score'])
    return dict(program=program,model=models[i]),dict(winner=i,candidates=hist)
def apply(model,rows):
    if 'program' not in model:return predict(model,rows)
    z=coordinates(rows)
    return np.clip(8+20*(z[0]+make(z,model['program'],model['model'])@model['model']['weights']),8,28)
def search(folder,n=96,seed=709988):
    start=time.monotonic()
    dev=[read(root/f'batch-{i}.json') for i in (1,2)]
    tests=[(d['training'],[t for k in ('base','clock','material','both') for t in d['groups'][k]['rows']])for d in dev]
    gen=np.random.default_rng(seed)
    def pick(items):return items[int(gen.integers(len(items)))]
    def make_front():
        return dict(coords=[pick(['s','k','c']),pick(['d','f','z','v','i']),pick(['l','w','r']),'h'],
                    warp=pick(['left','balanced','p','sqrt','endpoint']),power=pick([3,4,5,6,7]),nodes=pick([1,2,3,4,5,6]),
                    hinge=pick([1,2,3]),signal=pick(['tail','signed']),ridge=pick([1e-4,1e-5,1e-6]),
                    sort=pick(['mean','tail','rms','edge']))
    def check(program):
        es=[];hashes=[]
        for tr,te in tests:
            model,trace=learn(program,tr)
            e=abs(apply(model,te)-[r['truth'] for r in te])*inputs(te)[2]/20
            es.extend(list(e.reshape(4,-1)));hashes.append(digest(trace))
        es=np.array(es);means=es.mean(1);peak=es.max(1)
        return dict(program=program,means=means.tolist(),peak=peak.tolist(),streams=hashes,
                    risk=float(np.mean(means)+.04*np.mean(peak)+.4*max(means)+.03*max(peak)))
    first=[check([make_front()]) for _ in range(n)]
    put(folder/'first.json',first)
    elites=sorted(read(folder/'first.json'),key=lambda t:t['risk'])[:12]
    # A program receives the failure signature of the method it edits. For
    # the no-inheritance arm the same step operates on the same unsorted archive.
    # Both use the same draw of mutations, budget, and scoring function.
    initial=check([]);put(folder/'m0.json',[])
    put(folder/'leader.json',elites[0]['program'])

    def instruction(parent,gene):
        a=parent['program'][0];err=np.array(parent['means']).reshape(2,4)
        clock=abs(err[:,1]-err[:,0]).mean()
        shift=abs(err[:,2]-err[:,0]).mean()
        code=dict(gene)
        # Redirect the split generator to high-error regions. Branches depend
        # on actual cross-task feedback, never on the pending episode's labels.
        if clock>shift*.15 and code['repair']=='auto':
            code.update(repair='split',focus='tail')
        elif code['repair']=='auto':
            code.update(repair='refine',focus='edge')
        return [a,code]
    archive={'m2':[],'cut':[]}
    # Discard all selection information for cut, but keep full first-round compute.
    shuffle=gen.permutation(n)
    for i in range(n):
        gene=dict(width=pick([2,4,6,8,12]),diag=bool(gen.integers(2)),sort=pick(['mean','rms','tail','edge']),
                  ridge=pick([1e-3,1e-4,1e-5,1e-6]),repair=pick(['split','auto','refine','keep']),
                  focus=pick(['signed','tail','edge']))
        for name,parent in [('m2',elites[i%12]),('cut',first[shuffle[i]])]:
            child=check(instruction(parent,gene))
            archive[name].append(dict(**child,parent=digest(parent),gene=gene))
    # Complete reset: no previous styles, losses, fitted parameters or ranks.
    # The same second-round proposal edits apply, with a fair independent
    # coin substituting for unavailable first-round feedback when necessary.
    archive['fresh']=[]
    for item in archive['m2']:
        gene=item['gene'].copy()
        fresh=make_front()
        if gene['repair']=='auto':
            gene.update(repair='split',focus='tail') if gen.integers(2) else gene.update(repair='refine',focus='edge')
        archive['fresh'].append(dict(**check([fresh,gene]),parent=None,gene=item['gene']))
    print('leader',elites[0]['means'])
    for key in archive:
        win=min(archive[key],key=lambda t:t['risk'])
        put(folder/(key+'.json'),win['program'])
        if key=='m2':put(folder/'ancestor.json',win['program'][:1])
        print(key,win['program'],np.round(win['means'],4),np.round(win['peak'],4),flush=True)
    put(folder/'trace.json',dict(root=initial,seed=seed,width=n,archive=archive,seconds=time.monotonic()-start))
if __name__=='__main__':search(here/'generation')
