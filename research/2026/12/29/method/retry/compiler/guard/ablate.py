"""A same-parent control. Only inheritance of the recipe is disabled."""
import repair as agent
from repair import *
from inspect import getsource
def compare():
    spec=getsource(propose)
    prefix="if j%2==0 and prev and mode!='reset':"
    require(spec.count(prefix)==1,'editor mismatch')
    ns=dict(propose.__globals__)
    exec(compile(spec.replace(prefix,'if False:'),'<independent-recipes>','exec'),ns)
    live=read(out/'repaired.json')['results']['live']
    try:
        agent.propose=ns['propose']
        cut=[repair('live',j)for j in [0,1]]
    finally:agent.propose=propose
    for i in [0,1]:
        a,b=live[i]['history'],cut[i]['history']
        require(len(a)==len(b)==2 and digest(a[0])==digest(b[0]) and digest(a[1]["trace"])==digest(b[1]["trace"]),'leak')
        require(len(a[1]['options'])==len(b[1]['options'])==144,'unequal budgets')
    return cut
if __name__=='__main__':
    start=time.monotonic();cut=compare()
    put(out/'ablation.json',dict(cut=cut,seconds=time.monotonic()-start))
