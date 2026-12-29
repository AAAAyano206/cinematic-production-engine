"""Continuous camera fitted to measured camera centers. No frames read."""
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
@lru_cache
def course(arc):
    a=np.load('track.npy' if arc==5 else 'metric.npy')
    # Select only training cameras and smoothly distribute time by distance.
    ix=np.arange(3,71) if arc in (2,5) else np.arange(3,19)
    ix=ix[(ix%15!=5)&(ix%15!=11)]
    xyz=a[ix,:3,3]
    if arc in (2,5):xyz[-1]=xyz[0]
    b=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    s=CubicSpline(b/b[-1],xyz,bc_type='periodic' if arc in (2,5) else 'natural')
    samples=s(np.arange(480)/480.)
    return gaussian_filter1d(samples,7,axis=0,mode='wrap' if arc in (2,5) else 'nearest')
def aim(j,arc):
    if arc==4:
        eye=CubicSpline(np.arange(480),course(3))(j*.86)
        return eye,np.array([-.10,-.07,.74])
    eye=course(arc)[j]
    target=np.array([-.1,.14,.26])
    if arc==3:target+=np.array([0.,-.10,.5])
    return eye,target
