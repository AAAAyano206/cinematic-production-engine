"""Read actual simulator displacements only, one vote per cell."""
from induce import *
import sys
def compare(tag):
    report={};calls=0;elapsed=0
    for i in [1,2]:
        groups=read(folder/f'dev-{4027000+i}.json')['groups']
        d=read(folder/f'{tag}-scored-{i}.json')
        calls+=d['calls'];elapsed+=d['seconds']
        goal=np.array([r['public'][4] for c in CELLS for r in groups[c]['rows']])
        results=d['results']
        for k,t in results.items():
            q=np.array(t['q']);require(len(q)==256 and np.all((q>=8)&(q<=28)),k)
            err=abs(np.array(t['obs'])-goal).reshape(4,64)
            for m,v in [('mean',err.mean(1)),('worst',err.max(1)),('hits',(err<=1).sum(1))]:
                require(np.array_equal(t[m],v),m)
        for j,c in enumerate(CELLS):
            def cell(k):return {m:results[k][m][j]for m in ['mean','worst','hits']}
            def ok(a,b):
                x,y=cell(a),cell(b)
                return y['mean']<=x['mean']*.98 and y['worst']<=x['worst'] and y['hits']>=x['hits']
            chain=[ok('m2','new-parent'),ok('new-parent','new-learn')]
            failed=[k for k in results if k not in ['new-learn','new-parent','m2'] and cell(k)['mean']*.98<cell('new-learn')['mean']]
            report[f'{i}-{c}']=dict(chain=chain,failed=failed,passed=all(chain) and not failed)
    return dict(development_only=True,release=False,calls=calls,cpu_wall_sum=elapsed,cells=report,eligible=sum(x['passed']for x in report.values()))
if __name__=='__main__':
    tag=sys.argv[1];print(put(folder/(tag+'-review.json'),compare(tag)))
