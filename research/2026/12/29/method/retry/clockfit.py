"""Map public 9600 Hz response coordinates to the support clock."""
import numpy as np
from learner import read,root,here,put
def design(x,k):
    a,b,l,h,y=np.array(x).T
    p=(l-y)/(l-h)
    return np.column_stack([q*p**i for i in range(k+1)for q in (np.ones(len(a)),4*(a-1),4*(b-1),(l-110)/10,(h-48)/10)])
def calibrate():
    # No yield labels, no future row and no per-row low-frequency input.
    low=[];high=[]
    for n in (1,2):
        g=read(root/f'batch-{n}.json')['groups']
        for src,dst in [('base','clock'),('material','both')]:
            low.extend([t['public']for t in g[src]['rows']])
            high.extend([t['public']for t in g[dst]['rows']])
    delta=(np.array(high)-low)[:,2:]
    ans=[]
    for j,k in enumerate([0,0,5]):
        X=design(high,k)
        ans.append([k,np.linalg.solve(X.T@X+1e-5*np.eye(X.shape[1]),X.T@delta[:,j]).tolist()])
    return ans
def align(obs,hz,cal):
    if hz==4800:return obs
    if hz!=9600:raise ValueError(hz)
    x=np.array(obs)
    x[:,2:]-=np.column_stack([design(obs,k)@v for k,v in cal])
    return x.tolist()
if __name__=='__main__':put(here/'clock.json',calibrate())
