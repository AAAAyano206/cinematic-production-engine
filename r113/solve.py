"""Constrained metric camera and symmetric static car bundle. All coordinates in source pixels."""
import numpy as np
from scipy.optimize import least_squares
from pathlib import Path
import json,cv2,time,sys
D=Path(__file__).resolve().parent
obs={int(i):v for i,v in json.loads((D.parent/'landmarks/points.json').read_text()).items()}
# +x = driver's side, +y = up, +z = nose. Axle pitch/roll zero.
# One height for all axles. Rest positions in metres, not vehicle measurements.
template={'f_lamp':[.86,.73,1.83],'r_lamp':[.88,.86,-2.00],
'f_mirror':[1.055,1.035,.68],'f_handle':[.93,.84,-.04],
'r_handle':[.93,.855,-.99],'_b_top':[.72,1.36,-.26],
'_b_bottom':[.835,1.005,-.26],'_sail':[.75,1.065,-1.51]}
mean=np.array(list(template.values()))
std=np.tile([.055,.064,.092],(len(mean),1))
shape0=np.r_[mean.ravel(),.892,.329,.812]
scale=np.r_[std.ravel(),.034,.016,.036]
# yaw, horizontal range, eye height, focal length in px, aim height, lateral frame shift, roll
pri=np.array([[0,8.7,1.46,2600,.73,0,0],[45,9,1.48,2230,.73,25,0],
              [90,10,1.48,2380,.73,0,0],[135,11,1.52,2760,.73,-15,0],
              [180,8.7,1.48,2600,.73,0,0],[270,10,1.48,2530,.73,0,0]],float)
pri[:,4]=[1.06,1.13,1.15,1.14,1.04,1.14]
cstd=np.array([7,2.8,.32,800,.19,65,1.3])
def shape(x):
    car={}
    for side,s in zip('lr',[1,-1]):
        for f,z in zip('fr',[1.4,-1.4]):
            car[side+f+'_hub']=[s*x[-3],x[-2],z]
            car[side+f+'_ground']=[s*x[-1],0,z]
        for k,u in zip(template,x[:-3].reshape(-1,3)):car[side+k]=(u*[s,1,1]).tolist()
    return car
def project(params):
    a,dist,h,f,aim,shift,roll=params
    yaw=np.radians(a);tilt=np.arctan2(h-aim,dist)
    eye=np.array([np.sin(yaw)*dist,h,np.cos(yaw)*dist])
    r=np.array([np.cos(yaw),0,-np.sin(yaw)])
    look=np.array([0,aim,0])-eye;look/=np.linalg.norm(look)
    down=np.cross(look,r);B=np.array([r,down,look])
    c,s=np.cos(np.radians(roll)),np.sin(np.radians(roll))
    R=np.array([[c,-s,0],[s,c,0],[0,0,1]])@B
    K=np.array([[f,0,768+shift],[0,f,512],[0,0,1.]])
    return K@np.column_stack([R,-R@eye])
def xy(P,X):
    y=np.asarray(X)@P[:,:3].T+P[:,3]
    return y[...,:2]/y[...,2:]
def fit(hold=0,noground=False,rims=False):
    withheld=[3,6] if hold==36 else ([hold] if hold else [])
    ids=[i for i in obs if i not in withheld]
    cam=pri.copy()
    def residual(i,c,car,exclude=False):
        keys=[k for k in obs[i] if not exclude or (rims and k.endswith('_hub')) or not (k.endswith('_hub')or(noground and k.endswith('ground')))]
        d=xy(project(c),[car[k]for k in keys])-[obs[i][k] for k in keys]
        sigma=np.array([2.2 if 'hub' in k else (4.2 if 'ground' in k else 8.)for k in keys])
        penalty=(c-pri[i-1])/cstd
        if i in (1,5):penalty[0]*=6
        if i in (3,6):penalty[0]*=2
        return np.r_[(d/sigma[:,None]).ravel(),penalty]
    def cost(x):
        car=shape(x[:len(shape0)])
        return np.concatenate([(x[:len(shape0)]-shape0)/scale]+[residual(i,c,car)for i,c in zip(ids,x[len(shape0):].reshape(-1,7))])
    ix=np.array(ids)-1
    out=least_squares(cost,np.r_[shape0,cam[ix].ravel()],x_scale='jac',loss='soft_l1',f_scale=2,max_nfev=160)
    assert out.success
    car=shape(out.x[:len(shape0)]);cam[ix]=out.x[len(shape0):].reshape(-1,7)
    mode=hold
    for hold in withheld:
        cam[hold-1]=least_squares(lambda c:residual(hold,c,car,True),pri[hold-1],x_scale='jac',loss='soft_l1',f_scale=2).x
    hold=mode
    rows={}
    for i,pts in obs.items():
        P=project(cam[i-1]);uv={k:xy(P,car[k]).tolist()for k in pts}
        errors={k:float(np.linalg.norm(np.array(uv[k])-v))for k,v in pts.items()}
        rows[i]=dict(camera=cam[i-1].tolist(),P=P.tolist(),points=uv,err=errors)
    def tri(i):
        return np.array([obs[i][k]for k in ('lf_hub','lr_hub')],float).T.copy()
    h=cv2.triangulatePoints(np.array(rows[2]['P']),np.array(rows[4]['P']),tri(2),tri(4))
    pu=np.array(rows[3]['P'])@h
    te=np.linalg.norm(pu[:2]/pu[2]-tri(3),axis=0)
    print('hold',hold,noground,'tri',te.round(2),'hub',[round(v,2)for i in (2,3,4,6)if i==hold or not hold for k,v in rows[i]['err'].items()if 'hub'in k])
    return dict(hold=hold,exclude_tire=noground,structure=car,views=rows,tri03=te.tolist(),evaluations=out.nfev)
if __name__=='__main__':
    t=time.perf_counter()
    out=[fit(),fit(3),fit(6),fit(3,True),fit(6,True),fit(36),fit(36,True)]
    (D/'bundle.json').write_text(json.dumps(dict(cases=out,seconds=time.perf_counter()-t),indent=2)+'\n')
    for i,row in out[0]['views'].items(): print(i,np.round(row['camera'],2),{k:round(v,1)for k,v in row['err'].items()})
