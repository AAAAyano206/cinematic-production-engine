"""A separate synchronized camera for diagnostic visibility. Never cut into the primary take."""
import numpy as np
def project(i,path):
    u=np.clip((i-188)/158.,0,1)
    u=u*u*(3-2*u)
    center=np.r_[path[i],.52+u*.20+1.33*np.exp(-((i-268)/52.)**2)]+[.8-u,-.5-u,0]
    eye=center+[6.1-4.5*u,-6.7-.8*u,1.35-.61*u]
    f=center-eye
    f/=np.linalg.norm(f)
    side=np.cross(f,[0,0,1]);side/=np.linalg.norm(side)
    V=np.eye(4)
    V[:3,:3]=np.stack([side,-np.cross(side,f),f])
    V[:3,3]=-V[:3,:3]@eye
    return eye,V,np.array([[1020.,0,768],[0,1020.,420],[0,0,1.]])
