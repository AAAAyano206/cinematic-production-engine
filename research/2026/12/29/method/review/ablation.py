"""Counterfactual audit of development triage. No predictions selected here."""
from pathlib import Path
import json
r=Path(__file__).resolve().parents[1]
s=json.loads((r/'work-7/search.json').read_bytes())
def passes(a,b):
    return all(i['mean']<=.98*j['mean'] and i['hits']>=j['hits'] and i['worst']<=j['worst']
               for i,j in zip(a['groups'],b['groups'],strict=True))
parent=next(v for v in s['m1']['attempts'] if v['program']==s['m2']['selected']['program'][:1])
for arm in ['m2','cut']:
    trials=s[arm]['attempts']
    for rule,threshold in [('unconstrained',None),('m0',s['m0']),('ancestor',parent)]:
        pool=[t for t in trials if threshold is None or passes(t,threshold)]
        if not pool:print(arm,rule,0);continue
        best=min(pool,key=lambda t:t['loss'])
        print(arm,rule,len(pool),trials.index(best),best==s[arm]['selected'])
