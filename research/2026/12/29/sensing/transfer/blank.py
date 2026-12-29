"""Fresh equal-depth control. Discard both archived programs."""
import learn as e
from archive import *
def main():
    start=time.monotonic()
    e.DATA=e.load()
    train=list(range(30))
    parents=[dict(route=[0,.1],pairs=[['nodes','duration'],['curve','impulse']],
        emit=[s],query=s,kernels=['rational','smooth'])for s in 'uv']
    g=[[(0,'q'),(1,'f')],[['mix','sense','axis'],(0,'f')],[(1,'q'),['edge','axis','sense']]]
    log=[]
    for r in range(2):
        results=[]
        for p,k in e.generate(g,parents,r,'full'):
            key=digest(p)
            e.library[key]=p
            m=e.learn(p,train)
            sc,dec=e.evaluate(m,train)
            c=e.cost(np.stack([e.test(key,i)[2]for i in train]))
            ratio=e.cost(sc)/(c[:,0,0]+1e-10)
            stage=(c[:,1,0]/(c[:,0,0]+1e-10),c[:,0,1]/(c[:,0,0]+1e-10))
            results.append(dict(method=m,production=k,stage=[float(v.mean()) for v in stage],
                    loss=float(ratio.mean()+.35*ratio.max()),decisions=dec))
        log.append(results)
        g,parents=e.rewrite(g,results)
    write(here/'blank.json',dict(proposals=log,method=min(log[-1],key=lambda a:a['loss'])['method'],
                                  seconds=time.monotonic()-start))
if __name__=='__main__':main()
