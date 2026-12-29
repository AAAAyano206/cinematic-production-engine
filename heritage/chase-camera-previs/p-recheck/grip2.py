"""Small steering-wheel and gloved hands in the calibrated side-window charts.
The far arm, steering column and lower half of the rim are occluded by the dash.
A compact sport steering rack is a scene assumption, not measured vehicle data.
"""
import math
import cv2 as cv
import numpy as np

def install(m):
    view=m.view
    rect={2:(727,527,829,583),4:(488,525,580,580)}[view]
    x,y,u,v=rect
    original=m.car[y:v,x:u].copy()
    h,w=original.shape[:2];Y,X=np.indices((h,w));X=X+x;Y=Y+y
    if view==2:
        cx,cy,rx,ry,lean=772.,565.,21.,22.,.21
        valid=(Y<566+.057*(X-750))&(X+.86*(Y-556)<810)&(X>735)
        cover=((X-751)**2+(Y-561)**2<145)|((X-792)**2+(Y-561)**2<162)
    else:
        cx,cy,rx,ry,lean=536.,569.,20.,19.,-.31
        valid=(Y<574-.025*(X-496))&(Y>548-.094*(X-500))&(X<571)
        cover=((X-507)**2+(Y-567)**2<145)|((X-554)**2+(Y-563)**2<152)
    bg=cv.inpaint(original,(cover&valid).astype('uint8')*255,4,cv.INPAINT_TELEA)
    H,W=h*4,w*4
    old=m.render
    def draw(i):
        steer=m.trace[i,7]
        angle=steer*4.75*(1 if view==2 else -1)
        # Parametric rim plane with a projected depth component from the tilted column.
        def point(a,scale=1.):
            return np.array([cx+scale*(rx*math.cos(a)+lean*ry*math.sin(a)),cy+scale*ry*math.sin(a)])
        def pos(p):return tuple(np.rint(4*(p-[x,y])).astype(int))
        chip=cv.resize(bg,(W,H),interpolation=cv.INTER_CUBIC)
        def stroke(p,q,r,c):cv.line(chip,pos(p),pos(q),c,int(4*r),cv.LINE_AA)
        hub=np.array([cx,cy])
        for j in (0.,math.pi/2,math.pi):
            stroke(hub,point(angle+j,.93),4,(48,44,40))
            stroke(hub,point(angle+j,.93),1,(65,61,58))
        for j in range(40):
            a=j*math.pi/20;b=(j+1)*math.pi/20
            stroke(point(a),point(b),4,(45,41,37))
            stroke(point(a,1.065),point(b,1.065),1.2,(62,58,53))
        stroke(point(angle-math.pi/2-.075),point(angle-math.pi/2+.075),3.5,(101,136,157))
        for k in (0,1):
            a=k*math.pi+angle+(.3 if k else -.3)
            grab=point(a);axis=grab-hub;axis/=np.linalg.norm(axis)
            wrist=grab+axis*5.+np.array([4,4])
            fore=wrist+np.array([20 if view==2 else 15,22])
            stroke(fore,wrist,13,(48,45,42));stroke(fore,wrist,9,(58,54,50))
            stroke(wrist+(fore-wrist)*.24,wrist+(fore-wrist)*.31,11,(81,74,69))
            stroke(wrist,grab,11,(80,77,73))
            tangent=np.array([-axis[1],axis[0]])
            for n in (-3,-1,1,3):
                finger=grab+tangent*n
                stroke(finger+axis*3,finger-axis*3,2.75,(95,91,86))
                stroke(finger+axis*2-[0,.7],finger-axis*1-[0,.7],1.,(117,114,107))
            stroke(grab-axis*4,grab-axis*3+tangent*5,3,(97,94,89))
        rgb=cv.resize(chip,(w,h),interpolation=cv.INTER_AREA)
        rgb=np.where(valid[...,None],rgb,original)
        m.chassis[0,:3,y:v,x:u]=m.gpu(rgb.transpose(2,0,1))
        frame,state=old(i)
        state['column_rad']=float(steer*4.75)
        return frame,state
    m.render=draw
