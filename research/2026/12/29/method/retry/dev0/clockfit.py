"""Paired clock registration, fitted on past public measurements only."""
import numpy as np
from learner import read,root,here,put

def matrices(arr):
    a,b,l,h,y=np.asarray(arr).T
    p=(y-l)/(h-l)
    A=np.column_stack((np.ones(len(a)),a-1,b-1))
    B=np.column_stack((p*(1-p),p*(1-p)*(2*p-1)))
    return A,B,p
def calibrate():
    low=[];high=[]
    for n in (1,2):
        g=read(root/f'batch-{n}.json')['groups']
        low.extend([t['public']for t in g['base']['rows']])
        high.extend([t['public']for t in g['clock']['rows']])
    A,B,p=matrices(high)
    return dict(bounds=np.linalg.lstsq(A,(np.array(high)-low)[:,2:4],rcond=None)[0].tolist(),
                phase=np.linalg.lstsq(B,p-matrices(low)[2],rcond=None)[0].tolist())
def align(obs,hz,cal):
    if hz==4800:return obs
    if hz!=9600:raise ValueError(hz)
    x=np.array(obs);A,B,p=matrices(x)
    x[:,2:4]-=A@cal['bounds']
    x[:,4]=x[:,2]+(p-B@cal['phase'])*(x[:,3]-x[:,2])
    return x.tolist()
if __name__=='__main__':put(here/'clock.json',calibrate())
