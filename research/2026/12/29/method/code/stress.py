"""Unseen development collar between training region and final extrapolation."""
from data import *
if __name__=='__main__':
    start=time.monotonic()
    items=[]
    rng=np.random.default_rng(812091)
    for i in range(192):
        a,b=rng.uniform(.8,1.2,2)
        v=rng.uniform(*((.78,.8) if i%4<2 else (1.2,1.22)))
        if i%2:b=v
        else:a=v
        items.append(measure((a,b,rng.uniform(9,27)),4800))
    put(root/'collar.json',dict(seconds=time.monotonic()-start,rows=items))
