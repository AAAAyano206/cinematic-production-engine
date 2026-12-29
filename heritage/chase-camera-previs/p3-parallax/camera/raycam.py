"""A prescribed, smooth camera car in world coordinates. No image stabilization or per-frame fitting."""
import numpy as np, math,sys
import render as m
from pathlib import Path
old=m.pose
az,dist,h,focal,orbit,lag=map(float,sys.argv[7:13])
still='still' in m.mode
if still:
    m.trace[:]=m.trace[0].copy()
    m.trace[:,0]=np.arange(481)/120
    m.trace[:,4:12]=0
    m.brake[:]=0
    m.trails=[]
# Independent rail endpoints and aiming marks in metres. Preplanned, not read from the rendered vehicle.
key={
 2:([.17,4.98,9.86,14.58,19.3,24.16,29.12,34.2,39.4],[0,0,.47,2.17,4.2,6.21,8.3,10.45,12.66]),
 3:([.17,11.73,23.15,33.50,43.49,53.79,64.49,75.64,87.25],[0,0,.15,.94,2.70,4.48,5.98,7.26,8.34]),
 6:([.17,12.58,25.93,37.46,47.25,56.82,67.40,79.26,92.39],[0,0,.03,.57,1.40,3.23,5.04,6.71,8.22])}
def guide(t):
    if still:return np.array([.168,0.])
    v=np.array(key[m.stage]).T
    k=min(int(2*t),7);u=t*2-k
    a,b=v[k:k+2];c=v[k-1] if k else a*2-b;d=v[k+2] if k<7 else b*2-a
    return a+.5*u*((b-c)+u*((2*c-5*a+4*b-d)+u*(-c+3*a-3*b+d)))
def shot(i):
    orig,B,p=old(i)
    trans=np.linalg.solve(orig[:,:3],B-orig)
    t=i/120; yaw=p['yaw'];X,Y=p['X'],p['Y']
    # World X forward, world Y vehicle left. Smooth translation and independent damped head.
    a=math.radians(az+orbit*math.sin((t-2)*math.pi/4))
    mark=guide(t)
    chord=(1-t/4)*guide(0)+t/4*guide(4)
    rail=chord if not still else mark
    eye=rail+dist*np.array([math.cos(a),math.sin(a)])
    target=mark*(1-lag)+lag*chord
    # Body-local axes are left/up/forward.
    c,s=math.cos(yaw),math.sin(yaw)
    def local(q,z):
        dx,dy=q-[X,Y]
        return np.array([c*dy-s*dx,z,c*dx+s*dy])
    E=local(eye,h);L=local(target,.73)-E;L/=np.linalg.norm(L)
    R=np.cross(L,[0.,1.,0.]);R/=np.linalg.norm(R)
    rot=np.array([R,np.cross(L,R),L])
    P=np.array([[focal,0,640],[0,focal,360],[0,0,1.]])@np.column_stack((rot,-rot@E))
    H=np.eye(4);H[:3,:]+=trans
    theta=math.degrees(math.atan2(E[0],E[2]))
    p.update(az=theta,pan=math.radians(theta-m.base[0]),eye=[*eye,h],target=[*target,.73],projection=P.tolist())
    return P,P@H,p
m.pose=shot
m.xx,m.yy=m.x[:288,:288],m.y[:288,:288]
if 'shell' in m.mode:
    import shell
    shell.install(m)
if 'axle' in m.mode:
    import axle
    axle.install(m)
if "joint" in m.mode:
    import shell,axle,joint
    joint.install(m,shell,axle)
if "scan" in m.mode or "hull" in m.mode:
    import shell,axle,joint,scan
    scan.install(m,axle,joint,shell)
if "ends" in m.mode:
    import ends
    ends.install(m)
if "atlas" in m.mode:
    import atlas
    atlas.install(m)
if "sym" in m.mode:
    import symmetric
    symmetric.install(m)
if "cabin" in m.mode:
    import interior
    interior.install(m)
import light
light.install(m)
import grounded as contacttime,grip2
contacttime.enable()
if not any(k in m.mode for k in ('sym','atlas','cabin')):grip2.install(m)
if 'check' in m.mode:
    for i in (0,90,150,200,260,360,479):
        a,p=m.render(i)
        m.cv.imwrite(str(m.d/f'{m.name}-{i}.jpg'),a,[1,95])
else:m.run()
