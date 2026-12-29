"""Construct matched controls on the same parent without new-task labels."""
from researcher import *
def compare(history):
    ref=history['live'][2]
    parent=ref['parent']
    initial=history['live'][0]['editor']
    def select_arm(mode,ed):
        pool=edit(parent,ed,2,mode);metrics=[evaluate(t)[0]for t in pool]
        base=evaluate(parent)[0]
        def eligible(t):
            return (t['score']<base['score']-.02 and np.all(np.mean(t['mean'],axis=1)<=np.mean(base['mean'],axis=1))
                    and t['peak']<=base['peak'])
        valid=[j for j,s in enumerate(metrics)if eligible(s)]
        j=min(valid or list(range(12)),key=lambda j:metrics[j]['score'])
        return dict(parent=parent,editor=ed,pool=pool,metrics=metrics,eligible=valid,best=j,adopted=pool[j]if valid else parent)
    controls=dict(actual=select_arm('live',ref['editor']),
                  direct=select_arm('cut',ref['editor']),
                  old=select_arm('live',initial),
                  erased=select_arm('no-memory',(ref['editor'][:4]*len(ref['editor']))[:len(ref['editor'])]))
    ensure(controls['actual']['adopted']==ref['next'],'mismatched parent')
    ensure(controls['actual']['pool']==[v['program']for v in ref['candidates']],'wrong reconstitution')
    return controls
def freeze(history,trials):
    h=history['live']
    ensure([t['accepted']for t in h[:3]]==[True]*3,'need three successive changes')
    programs={'m0':BASE,**{'m'+str(i+1):h[i]['next']for i in range(3)}}
    for m in ('cut','restart','frozen','fixed-topic','no-memory'):
        programs[m]=history[m][2]['next']
    for k in ('direct','old','erased'):programs[k]=trials[k]['adopted']
    return programs
if __name__=='__main__':
    h=read(ROOT/'results/search.json')['branches']
    t=time.monotonic();controls=compare(h);ps=freeze(h,controls)
    print({k:digest(v)[:8]for k,v in ps.items()})
    write(ROOT/'results/controls.json',dict(branches=controls,programs=ps,seconds=time.monotonic()-t))
