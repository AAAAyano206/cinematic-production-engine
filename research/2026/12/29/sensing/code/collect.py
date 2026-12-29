from lab import *
import forward,time

def collect():
    start=time.monotonic()
    pack={}
    receipts=[]
    for task in DEV:
        for seed in (4101,4102,4103):
            x,p,q=inputs(seed)
            a=measure(task,np.vstack([x,p]),4800)
            if seed==4101:
                for hz in (4800,9600):
                    b=measure(task,x[:3],hz)
                    assert np.array_equal(b['peak'],forward.response(task,x[:3],hz))
                    np.savez_compressed(OUT/f'{task}-{hz}.npz',x=x[:3],hz=hz,**b)
            data=features(a)
            for key,v in data.items():pack[f'{task}_{seed}_{key}']=v
            y=truth(task,q)
            pack[f'{task}_{seed}_y']=y
            receipts.append(dict(task=task,seed=seed,peak=[float(y.min()),float(y.max())],
                                 sensors={k:v.std(0).tolist()for k,v in data.items()}))
    np.savez_compressed(OUT/'dev.npz',**pack)
    write(OUT/'collect.json',dict(records=receipts,seconds=time.monotonic()-start,numpy=np.__version__))
if __name__=='__main__':collect()
