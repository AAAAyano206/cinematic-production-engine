"""Within-support cross-fitting. The process knows neither the rig nor the labels of queries."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'transfer'))
import learn as l
import numpy as np
import policy as pol
import json

def fields(p,x,data,q,pair):
    y=data['peak'][:,0]
    s=[data[k] for k in pair]
    _,left,right=l.fit(p,x,data,q,pair)
    f=pol.fields(x,y,s,q)
    f={k:v[len(x):]for k,v in f.items()}
    f['gap']=(right-left)/(np.std(y)+1e-12)
    f['extent']=np.maximum(abs(f['u']),abs(f['v']))
    f['distance']=np.sqrt(pol.distances(pol.normalize(q),pol.normalize(x)).min(1))
    return left,right,f

def run(p,x,data,q,pair):
    local,raw,fq=fields(p,x,data,q,pair)
    folds=[np.arange(j,len(x),4) for j in range(4)]
    for j in (0,1):
        ids=x[:,j].argsort()
        folds.extend([ids[:8],ids[-8:]])
    bank=[]
    for valid in folds:
        keep=np.ones(len(x),bool)
        keep[valid]=False
        a,b,features=fields(p,x[keep],{k:v[keep]for k,v in data.items()},x[valid],pair)
        bank.append((a,b,data['peak'][valid,0],features))
    L,R,Y=[np.concatenate([row[j]for row in bank]) for j in range(3)]
    F={k:np.concatenate([row[-1][k]for row in bank]) for k in fq}
    foldid=np.repeat(np.arange(8),[len(row[0]) for row in bank])
    train=np.isin(foldid,[0,2,4,6])
    def probe(code):
        B=np.column_stack([np.ones(len(L)),*[np.clip(pol.expr(t,F),-5,5)for t in code]])
        Z=np.column_stack([np.ones(len(local)),*[np.clip(pol.expr(t,fq),-5,5)for t in code]])
        def coefficients(ix):
            A=(R-L)[ix,None]*B[ix]
            # Regularize around an even blend, on a dimensionless scale.
            lam=.05*np.sum((R-L)[ix]**2)+1.e-10
            return np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@(Y-.5*(R+L))[ix])
        cv=np.empty_like(Y)
        for ix in (train,~train):
            cv[~ix]=.5+B[~ix]@coefficients(ix)
        residual=abs(L+np.clip(cv,0,1)*(R-L)-Y)
        w=coefficients(np.ones(len(L),bool))
        z=np.clip(.5+Z@w,.01,.99)
        e=[float(residual[foldid==i].mean())for i in range(8)]
        return dict(code=code,score=float(np.mean(e)+.25*max(e)+.06*residual.max()),
                    folds=e,coef=w.tolist()),local+z*(raw-local),residual
    def propose(parent,grammar,g,mode):
        previous=probe(parent)[2]
        hard=int(np.argmax([previous[foldid==i].mean()for i in range(8)]))
        order=sorted(F,key=lambda k:-abs(pol.standard(F[k])@pol.standard(previous)))
        if mode=='blank':order=sorted(F)
        logs=[];preds=[]
        for i in range(12):
            rng=np.random.default_rng(7120+g*100+i)
            op,link=grammar[i%len(grammar)]
            u=order[i%4]
            v=order[int(rng.integers(1,len(order)))]
            term=[op,u,v]
            if parent and mode!='cut':
                term=[link,parent[i%len(parent)],term]
            terms=[term] if not parent or mode=='cut' else [*parent,term]
            row,pred,_=probe(terms)
            row['grammar']=[op,link]
            logs.append(row);preds.append(pred)
        best=int(np.argmin([row['score'] for row in logs]))
        # Choose the rules used in the NEXT generation by errors on different folds.
        leaders=sorted(logs,key=lambda a:a['folds'][hard])[:3]
        grammar2=[[a['grammar'][1],b['grammar'][0]]for a,b in zip(leaders,leaders[1:]+leaders[:1])]
        return dict(topic=hard,rank=order,grammar=grammar,candidates=logs,next=grammar2,
                    winner=best),preds[best]
    init=[['cross','mix'],['bend','edge'],['edge','cross'],['mix','bend']]
    first,y1=propose([],init,1,'full')
    parent=first['candidates'][first['winner']]['code']
    history={'first':first}
    results=dict(first=y1,anchor=probe([])[1],shadow=local,augmented=raw)
    for mode in ['second','cut','frozen','blank']:
        gram=init if mode in ('blank','frozen') else first['next']
        row,pred=propose([]if mode=='blank'else parent,gram,2,mode)
        history[mode]=row
        results[mode]=pred
    return dict(history=history,predictions=results)

if __name__=='__main__':
    msg=json.loads(input())
    x,q=np.asarray(msg['x']),np.asarray(msg['q'])
    data={k:np.array(v) for k,v in msg['data'].items()}
    print(json.dumps(run(msg['p'],x,data,q,msg['pair']),allow_nan=False,default=lambda v:v.tolist()))
