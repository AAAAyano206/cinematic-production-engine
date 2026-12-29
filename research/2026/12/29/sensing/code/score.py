from lab import *
from intervals import paired
import time

def judge():
    start=time.monotonic()
    pred=read(OUT/'predictions.json')
    truth=read(OUT/'truth.json')
    ensure(sha(OUT/'predictions.json')==truth['lock']['predictions'],'lock')
    yy=np.array(truth['y'])
    tables={};errors={};decisions={}
    for name in [*pred['cases'][0]['rows'],'Araw','Alocal','Braw','Blocal']:
        arm,field=next(((name[0]+'second',k)for k in ('local','raw') if name[1:]==k),(name,'guard'))
        rows=[c['rows'][arm]for c in pred['cases']]
        v=np.array([r[field] for r in rows])
        s=np.stack([stats(p,t) for p,t in zip(v,yy)])
        errors[name]=np.abs(v.reshape(4,2,64).repeat(2,axis=1)-yy).reshape(2,2,4,64)
        tables[name]=dict(by_task=s.reshape(2,2,4,4)[:,:,:,0].mean((0,2)).tolist(),
                          cells=s.tolist(),gates=[a.get('gate')for a in rows])
    for key in ('A','B'):
        end=key+'second'
        def vals(n):return np.array(tables[n]['cells'])
        eligible=passed(vals(key+'first'),vals(key+'start'))&passed(vals(end),vals(key+'first'))
        controls={}
        for n in tables:
            if n in (end,key+'start',key+'first')or (n[0]in 'AB' and n[0]!=key):continue
            delta=errors[n]-errors[end]
            ci=paired(delta,81351)
            good=(vals(end)[:,:,0]<=.98*vals(n)[:,:,0])&(vals(end)[:,:,0]<vals(n)[:,:,0])
            eligible &=good
            controls[n]=dict(ci=ci,win=int(good.sum()),worse=int((delta.mean(-1)<0).sum()))
        def harm(n,b):
            a=vals(key+n)[:,:,0];c=vals(key+b)[:,:,0]
            return dict(harm=int((a>c).sum()),win=int((a<c).sum()),tie=int((a==c).sum()))
        decisions[key]=dict(eligible=int(eligible.sum()),controls=controls,
               first=int(passed(vals(key+'first'),vals(key+'start')).sum()),
               second=int(passed(vals(end),vals(key+'first')).sum()),
               raw=harm('raw','local'),protected=harm('second','local'),cut=harm('second','cut'),
               counters=harm('second','matched-peak'),
               diagnostic=read(OUT/('development.json'if key=='A'else 'active.json'))['diagnostic'])
    write(OUT/'scores.json',dict(tables=tables,decisions=decisions,seconds=time.monotonic()-start))
if __name__=='__main__':judge()
