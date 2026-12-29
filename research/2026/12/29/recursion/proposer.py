"""A bounded, data-only polynomial DSL for inverse calibration and proposal edits.

Each immutable program specifies both a numerical proposal and the grammar used
to build its successor. No file access, arbitrary code generation or solver calls.
"""
import itertools
import numpy as np

NAMES=('position','stiffness','damping','left','right')
ROOT=['',*'01234','00','01','02','03','04','11','12','13','14','22','23','24','33','34','44']
WIDTH=12
def seed():
    return dict(terms=[],weights=[],language=ROOT.copy(),scale=0,parents=[])
def variables(tasks):
    # Normalize a bracket only by values visible to the optimizer.
    a,b,l,h,y=np.asarray(tasks,float).T
    if not np.isfinite([a,b,l,h,y]).all() or np.any(abs(h-l)<1e-10):
        raise ValueError('invalid calibration bracket')
    p=np.clip((y-l)/(h-l),0.,1.)
    return p,np.column_stack((p*2-1,(a-1)*4,(b-1)*4,(l-100)/50,(h-80)/50))
def matrix(terms,p,x):
    def term(t):
        if len(t)>6 or any(ch not in '01234' for ch in t):
            raise ValueError('out of grammar')
        out=p*(1-p)
        for ch in t:out=out*x[:,int(ch)]
        return out
    return np.column_stack([term(t) for t in terms]) if terms else np.empty((len(p),0))
def propose(program,tasks):
    p,x=variables(tasks)
    if len(program['terms'])!=len(program['weights']) or len(program['terms'])>32:
        raise ValueError('invalid program')
    delta=matrix(program['terms'],p,x)@np.asarray(program['weights'])
    raw=8.+20.*(p+delta)
    if not np.isfinite(raw).all():raise ValueError('nonfinite')
    return np.clip(raw,8.,28.)
def fit(terms,p,x,truth):
    mat=matrix(terms,p,x)
    # Fixed regularization, no per-arm or per-generation hyperparameter search.
    w=np.linalg.solve(mat.T@mat+np.eye(len(terms))*1.e-5,mat.T@(truth-p))
    return w.tolist(),float(np.mean(abs(p+mat@w-truth)))
def retrain(tasks,labels):
    p,x=variables(tasks)
    w,_=fit(ROOT,p,x,(np.asarray(labels)-8.)/20.)
    return dict(terms=ROOT.copy(),weights=w,language=ROOT.copy(),scale=0,parents=[])
def expression(t):
    return '*'.join(NAMES[int(ch)] for ch in t) or '1'
def edit(parent,tasks,labels,blocked,inherit=True):
    """Build, rank and emit one child. 'inherit' only controls the search grammar."""
    p,x=variables(tasks);truth=(np.array(labels)-8.)/20.
    residual=truth-(propose(parent,tasks)-8.)/20.
    def order(language):
        terms=sorted(set(language)-set(parent['terms'])-set(blocked))
        if not terms:return []
        mat=matrix(terms,p,x)
        corr=np.abs(residual@mat)/(np.linalg.norm(mat,axis=0)+1e-12)
        return [terms[j] for j in np.argsort(-corr,kind='stable')]
    language=parent['language'] if inherit else ROOT
    shortlist=order(language)[:WIDTH]
    if not shortlist:raise ValueError('exhausted grammar')
    options=[]
    for term in shortlist:
        terms=parent['terms']+[term]
        w,loss=fit(terms,p,x,truth)
        options.append((loss,term,w))
    loss,term,w=min(options)
    # Inherit a new set of admissible edits from the strongest residuals.
    # Later grammars can combine previously synthesized terms recursively.
    pivots=sorted(set([term,*shortlist[:3]]))
    new=set(language)
    if inherit:
        for s,t in itertools.product(pivots,['0','1','2','3','4',*pivots]):
            if len(s+t)<=6:new.add(''.join(sorted(s+t)))
    child=dict(terms=parent['terms']+[term],weights=w,language=sorted(new),
               scale=parent['scale']+1,parents=pivots if inherit else [])
    record=dict(worst_training_row=int(abs(residual).argmax()),
                max_parameter_error_kn=float(20*abs(residual).max()),
                chosen=term,added_expression=expression(term),new_grammar=sorted(new-set(language)),
                fits=[dict(term=t,training_mae_kn=20*e) for e,t,_ in options])
    return child,record
