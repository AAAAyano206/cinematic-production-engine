"""Frozen gate. No access to the optimizer or simulator."""
import numpy as np
ARMS=('m0','ancestor','m2','cut','fixed','reset','leader','fresh','legacy','unaligned')
CELLS=('base','clock','material','both')
N=64

def require(condition,msg):
    if not condition:raise ValueError(msg)
def metrics(e):
    require(len(e)==N and np.isfinite(e).all(),'incomplete observations')
    return dict(mean=float(e.mean()),worst=float(e.max()),hits=int(sum(e<=1)))
def judge(groups):
    require(set(groups)==set(CELLS),'cell set')
    out={};errors={};fail=[]
    for cell in CELLS:
        g=groups[cell]; rows=g['rows']
        require(len(rows)==N and set(g['arms'])==set(ARMS),'task/arm count')
        require(all(t['hz']==(9600 if cell in ['clock','both'] else 4800) for t in rows),'clock')
        y=np.array([t['public'][4] for t in rows])
        e={}
        for arm,record in g['arms'].items():
            x=np.array(record['proposal'])
            require(x.shape==(N,) and np.all((x>=8)&(x<=28)),'proposal')
            z=np.array(record['measured'])
            require(z.shape==x.shape,'measurement')
            e[arm]=abs(z-y)
        stats={n:metrics(a) for n,a in e.items()}
        for prev,nxt in [('m0','ancestor'),('ancestor','m2')]:
            a,b=stats[prev],stats[nxt]
            if a['mean']<=0 or b['mean']>.98*a['mean']:fail.append([cell,nxt,'mean'])
            if b['worst']>a['worst']:fail.append([cell,nxt,'worst'])
            if b['hits']<a['hits']:fail.append([cell,nxt,'hits'])
        for n in ('cut','reset','fixed','leader','fresh','legacy'):
            if stats['m2']['mean']>.98*stats[n]['mean'] or stats[n]['mean']==0:fail.append([cell,n,'control'])
        for n in ARMS:
            delta=e[n]-e['m2']
            stats[n]['m2_wtl']=[int(sum(delta>1e-9)),int(sum(abs(delta)<=1e-9)),int(sum(delta< -1e-9))]
        out[cell]=stats;errors[cell]=e
    for i in range(N):
        a,b,c,d=[groups[k]['rows'][i] for k in CELLS]
        require(a['public'][:2]==b['public'][:2] and c['public'][:2]==d['public'][:2],'unpaired clock')
        require(len({v['truth'] for v in (a,b,c,d)})==1,'unpaired target')
        require(all(.8<=v<=1.2 for v in a['public'][:2]),'bad base material')
        j=i%2
        require(a['public'][1-j]==c['public'][1-j],'unpaired material')
        v=c['public'][j]
        require((.68<=v<=.78) if i%4<2 else (1.22<=v<=1.32),'bad stress')
    require(len(set(t['truth'] for t in groups['base']['rows']))==N,'duplicated task')
    m=[out[k]['m2']['mean'] for k in CELLS]
    return dict(cells=out,failed=fail,pass_batch=not fail,
                effects=dict(clock=m[1]-m[0],material=m[2]-m[0],interaction=m[3]-m[2]-m[1]+m[0]))
def paired(batches):
    require(len(batches)==2,'two batches')
    a,b=batches
    require(not {t['truth'] for t in a['base']['rows']}&{t['truth'] for t in b['base']['rows']},'cross-batch duplicate')
    result=[judge(g) for g in batches]
    # Cluster paired contrasts by base condition. Do not count the four cells as independent.
    boot={};rng=np.random.default_rng(61331)
    ix=rng.integers(0,N,(10000,2,N))
    for key in ['cut','fixed','reset','ancestor','leader','fresh','legacy']:
        def loss(g,arm):
            return np.mean([abs(np.array(g[c]['arms'][arm]['measured'])-[r['public'][4] for r in g[c]['rows']]) for c in CELLS],axis=0)
        gaps=np.stack([loss(g,key)-loss(g,'m2') for g in batches])
        sample=np.stack([gaps[i][ix[:,i]] for i in range(2)],axis=1).mean((1,2))
        boot[key]=np.quantile(sample,[.0125,.9875]).tolist()
    passed=all(a['pass_batch'] for a in result) and all(v[0]>0 for v in boot.values())
    return dict(batches=result,paired95=boot,bounded_evidence=bool(passed),phase_release=False)
