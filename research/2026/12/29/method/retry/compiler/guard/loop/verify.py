"""Audit reproducibility, promotions, stopping and independent recipe ablation."""
from iterate import *
from transfer import check
from copy import deepcopy
def validate(history):
    require(set(history)=={'live','static','cut','shuffle'},'arms')
    counts={}
    for m,tracks in history.items():
        require(len(tracks)==2,'domains')
        for i,t in enumerate(tracks):
            active=[];miss=0;edits=[];logs=t['history']
            for k,l in enumerate(logs):
                require(k<6 and miss<2 and l['edits_in']==edits,'invalid continuation')
                require(l['before']==digest(active) and len(l['recipes'])==12,'lost parent')
                require(l['accepted']==acceptable(l['best'])==(l['eligible']>0),'bad promotion')
                if l['accepted']:active.append(l['best']);miss=0
                else:miss+=1
                require(l['after']==digest(active) and l['failed_in_row']==miss,'wrong rollback')
                edits=l['edits_out']
            require(t['active']==active and (miss==2 or len(logs)==6),'early exit')
            counts[f'{m}-{i}']=[len(logs),len(active),len({q['proposals']for q in logs})]
    return counts
def verify():
    prior=read(path/'history.json')['results']
    counts=validate(prior)
    require(digest(run()['results'])==digest(prior),'nonreproducible proposals')
    for i in [0,1]:
        a,b=[prior[k][i]['history']for k in ['live','cut']]
        require(a[0]==b[0] and a[1]['trace']==b[1]['trace'],'different start')
    corrupt=[]
    for field,val in [('accepted',False),('before','wrong'),('after','wrong'),('edits_in',['bad'])]:
        copy=deepcopy(prior);copy['live'][0]['history'][0][field]=val
        try:validate(copy)
        except ValueError:corrupt.append(field)
    require(len(corrupt)==4,'mutation escaped')
    counts['mutations_rejected']=corrupt
    outcomes=[];calls=0
    for i in (1,2):
        d=read(out/f'dev-{4027100+i}.json')
        tr,te=unpack(d);cache={};seen={}
        rows=[r for c in CELLS for r in d['groups'][c]['rows']]
        target=np.array([r['public'][4]for r in rows])
        original=read(out/f'result-{i}.json')['results']
        bank={k:scorestyle(plan,tr,te)[0]for k,plan in plans().items() if k!='ancestor'}
        for k in bank:require(bank[k].tolist()==original[k]['q'],'input')
        for r in original.values():
            for j,v in enumerate(r['q']):seen[j,v]=r['obs'][j]
        n=len(seen)
        record=read(path/f'replay-{i}.json')
        arms=record['results']
        expected=set()
        for k,pair in prior.items():
            for depth in range(1,1+max(len(v['active']) for v in pair)):
                label=k+str(depth);expected.add(label)
                q=check.apply([v['active'][:depth]for v in pair],bank,tr,te,cache)
                r=arms[label];require(r['q']==q.tolist(),'proposal discrepancy')
                for j,v in enumerate(q):require(seen.setdefault((j,v),r['obs'][j])==r['obs'][j],'inconsistent response')
                e=abs(np.array(r['obs'])-target).reshape(4,64)
                require(r['mean']==e.mean(1).tolist() and r['worst']==e.max(1).tolist()and r['hits']==(e<=1).sum(1).tolist(),'scores')
        require(expected==set(arms)and len(seen)-n==record['calls'],'budget')
        calls+=record['calls']
        def wins(a,b):
            return [x<=.98*y and u<=v and k>=l for x,y,u,v,k,l in zip(a['mean'],b['mean'],a['worst'],b['worst'],a['hits'],b['hits'])]
        a,b=arms['live2'],arms['cut2']
        outcomes.append(dict(first=wins(arms['live1'],original['m2']),second=wins(a,arms['live1']),
                           vs_cut=wins(a,b),identical=sum(u==v for u,v in zip(a['q'],b['q'],strict=True))))
    return dict(programs=counts,batches=outcomes,calls=calls,development_only=True,blind_opened=False)
if __name__=='__main__':
    start=time.monotonic();report=verify()
    print(json.dumps(dict(report,seconds=time.monotonic()-start)))
