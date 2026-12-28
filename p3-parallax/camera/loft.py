"""Reconstruct one rigid volume from three fixed body silhouettes and measured camera estimates."""
from pathlib import Path
import numpy as np, cv2 as cv, sys,json
from scipy.ndimage import gaussian_filter,distance_transform_edt
from skimage.measure import marching_cubes
d=Path(sys.argv[1]);cams=json.loads((d/'cams.json').read_text())
def project(params):
    a,dist,h,f,aim,shift,roll=params
    yaw=np.radians(a);eye=np.array([np.sin(yaw)*dist,h,np.cos(yaw)*dist])
    r=np.array([np.cos(yaw),0,-np.sin(yaw)])
    look=np.array([0,aim,0])-eye;look/=np.linalg.norm(look)
    c,s=np.cos(np.radians(roll)),np.sin(np.radians(roll))
    R=np.array([[c,-s,0],[s,c,0],[0,0,1]])@np.array([r,np.cross(look,r),look])
    return np.array([[f,0,768+shift],[0,f,512],[0,0,1.]])@np.column_stack([R,-R@eye])
layers=[]
for k in (2,3,4):
    P=project(cams[str(k)])
    a=cv.imread(str(d/('body.png' if k==3 else f'body{k:02}.png')),0)
    if k==3:a=np.pad(a,((440,159),(150,146)))
    inside=a>125
    # Model wheel wells once in local coordinates, not by intersecting the three projected cutouts.
    for u in range(1,1535):
        pos=np.flatnonzero(inside[:,u])
        if not len(pos):continue
        y=pos[0]
        inside[y:min(971,pos[-1]+1),u]=True
    lower=np.arange(1024)[:,None]
    floor=np.where(inside,lower,0).max(axis=0)
    # Close only the bottom notches, using the outer contour for the lower sill.
    from scipy.ndimage import grey_closing
    end=grey_closing(floor,267)
    inside|=(lower>floor)&(lower<end)&(floor>0)
    sd=(distance_transform_edt(inside)-distance_transform_edt(~inside)).astype('f')
    layers.append((P,sd))
step=.009
xs=np.arange(-1.05,1.051,step,dtype='f')
ys=np.arange(.02,1.64,step,dtype='f')
zs=np.arange(-2.52,2.52,step,dtype='f')
Y,Z=np.meshgrid(ys,zs,indexing='ij')
volume=np.empty((len(xs),len(ys),len(zs)),dtype='f')
for j,xx in enumerate(xs):
    x=abs(xx)
    base=np.minimum.reduce([Y-.137,1.49-Y,2.39-np.abs(Z),.933-.103*np.maximum(np.abs(Z)-1.72,0)**2-.37*np.maximum(0,Y-.87)-x])
    for P,sd in layers:
        u,v,w=[a*x+b*Y+c*Z+e for a,b,c,e in P.tolist()]
        margin=cv.remap(sd,u/w,v/w,cv.INTER_LINEAR,borderValue=-1000)
        base=np.minimum(base,(margin+2.0)*w/P[0,:3].dot(P[0,:3])**.5)
    # Inset radiused corners and arch volumes on both flanks, down to the threshold.
    corner=.37-np.hypot(max(0.,x-.547),np.maximum(0,np.abs(Z)-1.98))
    arch=np.hypot((np.abs(Z)-1.40),np.maximum(Y-.313,0))-.377
    base=np.minimum(base,np.minimum(corner,np.maximum(arch,.49-x)))
    volume[j]=base
volume=gaussian_filter(volume,1.5)
v,f,_,_=marching_cubes(volume,0,spacing=(step,)*3)
v+=np.array([xs[0],ys[0],zs[0]])
print(len(v),len(f),v.min(0),v.max(0))
np.savez_compressed(d/'hull.npz',v=np.c_[v,np.ones(len(v))].astype('f'),f=f.astype('i'))
