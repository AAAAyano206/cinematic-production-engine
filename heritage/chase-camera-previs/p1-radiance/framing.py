"""A separate, fixed-lens insert based on fitted 3D support, without per-frame image warps."""
from functools import lru_cache
import numpy as np
from fitted import classify_parts
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from course import course
@lru_cache
def design():
    samples=np.load('robust.npz')['samples']
    pts=samples[:,:3]
    pts=pts[(classify_parts(pts)>0)&(samples[:,7]==2)][::4]
    # Keep distance inside measured camera corridor and pan from projected support.
    path=CubicSpline(np.arange(480),course(3))(np.linspace(14,362,480))
    aim=np.tile([-.1,.15,.45],(len(path),1))
    def unit(a):return a/np.linalg.norm(a,axis=-1,keepdims=True)
    for _ in range(4):
        z=unit(aim-path);x=unit(np.cross(z,[0.,1.,0.]));y=np.cross(z,x)
        R=np.stack([x,y,z],axis=1)
        ext=[]
        for eye,r in zip(path[::8],R[::8]):
            v=(pts-eye)@r.T;uv=v[:,:2]/v[:,2:]
            ext.append(np.quantile(uv,[.001,.999],axis=0))
        bounds=CubicSpline(np.arange(0,480,8),ext)(np.arange(480))
        mid=gaussian_filter1d(bounds.mean(axis=1),14,axis=0)
        aim=path+4*unit(z+x*mid[:,0:1]+y*(mid[:,1:2]+.022))
    span=(bounds[:,1]-bounds[:,0]).max(axis=0)
    f=min(.83,.90/span[0],.63/span[1])
    return path,aim,f
