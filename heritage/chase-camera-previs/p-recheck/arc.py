"""Rerender P3.6 from the source surfaces and motion, never recrop its movie."""
import sys, math
from pathlib import Path
import numpy as np
import render as m
assert m.stage in (2,3,6) and m.view in (2,4)
az,tracking,framing,elevation=map(float,sys.argv[7:11])
old=m.pose
def shot(i):
    P,B,state=old(i)
    local=np.linalg.solve(P[:,:3],B-P)
    time=i/120
    # Locked to the chassis when tracking is zero. The rear hub gives an optical reference.
    theta=az-math.degrees(state['yaw'])*tracking
    args=m.base.copy()
    args[0]=theta;args[1]=16.4;args[2]=elevation;args[-1]=.11*math.cos(time*3.04)
    # Gentle arc, settled during the steering unwind; keep the wheel reference.
    if m.stage==2:
        u=max(0,min(1,(time-1.62)/2.12))
        theta=az+tracking*(u*u*(3-2*u)*9-2*math.sin(min(1,time/.54)*math.pi*.5))
        args[0]=theta
        args[1]=16.4+.84*math.cos(.84*time)
    Q=m.project(args)
    transform=np.eye(4);transform[:3,:]+=local
    corners=np.array([[x,y,z] for x in (-.94,.94) for y in (0.,1.48) for z in (-2.32,2.32)])
    dst=m.xy(Q,corners)
    center=(dst.min(0)+dst.max(0))*.5
    f=1280*framing/np.ptp(dst[:,0])
    # Smooth the pan using a fixed focal length at the nominal view.
    if tracking!=0:
        f=framing*1280/850
    K=np.array([[f,0,640-center[0]*f],[0,f,363-center[1]*f],[0,0,1]])
    # Constant longitudinal pace. A partial pan retains some optical lead or lag.
    if m.stage in (3,6):
        lead=m.trace[i,1]-m.trace[0,1]-(m.trace[-1,1]-m.trace[0,1])*time/4
        K[0,2]-=lead*(86 if m.stage==6 else 87)
        if m.stage==6: K[0,2]+=50
        state['lead_m']=float(lead)
    if m.stage==2:
        K[0,2]+=62*math.cos(time*.95+.18)
    Q=K@Q
    state['pan']=math.radians(theta-m.base[0]);state['az']=theta
    return Q,Q@transform,state
m.pose=shot
m.xx,m.yy=m.x[:288,:288],m.y[:288,:288]
if 'marks' in m.mode:
    import contacttime as markers
    markers.enable()
if 'course' in m.mode:
    import runway
    runway.enable()
if 'tray' in m.mode:
    import bevel
    bevel.enable()
if 'floor' in m.mode:
    import contact
    contact.enable()
if 'glove' in m.mode:
    import grip2 as grip
    grip.install(m)
m.run()
