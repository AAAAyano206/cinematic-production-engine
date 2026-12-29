"""Learn production rules by reflecting on paired edits that did not use the parent."""
from program import *
def effective(program):
    paths=[]
    for r in corpus():
        sig=signature(inputs(r['seed'])[0],np.array(r['initial']))
        paths.append(digest(path_for(program,sig)))
    return paths
def synthesize(a,b,keep):
    # Admit an operation to the rewrite grammar if its children depend on
    # the parent and the change improves the paired cost on average.
    by={}
    for p,q in zip(a['options'],b['options'],strict=True):
        ensure(p['edit']==q['edit'],'unmatched interventions')
        gain=q['metrics']['loss']-p['metrics']['loss']
        by.setdefault(p['edit'],[]).append(gain)
    for op,vals in by.items():
        if max(map(abs,vals))<1e-11:keep[op]='attach'
        elif np.mean(vals)<0:keep[op]='replace-tail'
        else:keep[op]='retain'
    return keep
def apply_edits(row,code,cut):
    if not code:return row
    parent=row['parent'];r=corpus()[row['focus']]
    central=BASE if cut else path_for(parent,signature(inputs(r['seed'])[0],np.array(r['initial'])))
    base=central.get('members',[central])
    old=measure(parent)
    before=np.mean(np.array(old['errors']).reshape(4,4,4),axis=(0,2))
    for item in row['options']:
        op=code.get(item['edit'],'retain')
        if op=='retain':continue
        cmd=item['addition'];b=cmd['body']
        # A fresh copy: generated archives are immutable across trials.
        if op=='attach':
            expr=base[0]['code'][-1:]+b['code']
            revised=dict(b['members'][0],code=expr)
            members=[revised,*base[:2]]
        else:
            expr=base[0]['code'][:-1]+b['code'][-1:]
            members=[dict(b['members'][0],code=expr),*b['members'][1:2]]
        cmd['body']=dict(b,code=expr,members=members)
        m=measure(parent+[cmd]);item['metrics']=m
        after=np.mean(np.array(m['errors']).reshape(4,4,4),axis=(0,2))
        item['admit']=bool(m['loss']<old['loss']-.02 and np.all(after<=before+1e-12)
                           and np.max(m['peak'])<=np.max(old['peak'])+1e-12)
    return row
def pick(row,other=None):
    labels=[];p=row['parent']
    for k,c in enumerate(row['options']):
        duplicate=False
        if other is not None:
            q=other['options'][k]
            duplicate=effective(p+[c['addition']])==effective(p+[q['addition']])
        labels.append(bool(c['admit'] and not duplicate))
    winners=[j for j,v in enumerate(labels)if v]
    best=min(winners or range(len(labels)),key=lambda k:row['options'][k]['metrics']['loss'])
    after=p+[row['options'][best]['addition']]if winners else p
    return dict(row,accepted_slots=winners,accept=bool(winners),best=best,after=after)
def evaluate(turn,parent,archive,mode,code):
    return apply_edits(cycle(parent,turn,mode,archive,measure(parent)),code,mode in ('cut','restart'))
def paired_search():
    log=[];history=seed_archive();parent=[];edits={};fail=0
    for turn in range(6):
        a=evaluate(turn,parent,history,'live',edits)
        b=evaluate(turn,parent,history,'cut',edits)
        child=pick(a,b if parent else None);ablation=pick(b)
        # Even when candidate lists differ, identical deployed methods are a veto.
        equivalent=effective(child['after'])==effective(ablation['after'])
        accept=child['accept'] and (not parent or not equivalent)
        new=parent if not accept else child['after']
        next_edits=synthesize(a,b,dict(edits)) if parent else {}
        log.append(dict(live=child,cut=ablation,editor=edits,next_editor=next_edits,
                        equivalent=equivalent,accept=accept,after=new))
        for item in a['options']:history.extend(item['addition']['body']['members'])
        print(turn,accept,child['best'],ablation['best'],equivalent,next_edits,flush=True)
        fail=0 if accept else fail+1
        parent=new;edits=next_edits
        if fail>=2:break
    return log
if __name__=='__main__':
    start=time.monotonic();log=paired_search()
    write(home/'causal.json',dict(log=log,seconds=time.monotonic()-start,distinct=arm.cache_info().misses))
