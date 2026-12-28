"""Estimate macroscopic body normals in vehicle space, trace reflected rays into the airfield panorama."""
import math, torch as t,torch.nn.functional as F
def install(m):
    old=m.tex;oldpose=m.pose
    def pose(i):
        P,B,p=oldpose(i)
        m.eye_body=m.rays(B)[0]
        m.yaw=p['yaw']
        return P,B,p
    def sampler(a,u,v,*args):
        out=old(a,u,v,*args)
        if a is not m.chassis:return out
        x,y,z,ok=m.point
        def norm(q):return q/q.norm(dim=0).clamp_min(1e-6)
        pos=t.stack([x,y,z])
        eye=m.gpu(m.eye_body)[:,None,None]
        V=norm(eye-pos)
        d1=pos.roll(2,1)-pos.roll(-2,1)
        d2=pos.roll(2,2)-pos.roll(-2,2)
        N=norm(t.linalg.cross(d1,d2,dim=0))
        good=(d1.norm(dim=0)<.14)&(d2.norm(dim=0)<.14)&ok
        N=t.where((N*V).sum(0)>0,N,-N)*good
        # Reject silhouette jumps before smoothing the triangulated visual hull.
        for k in [9,13]:N=F.avg_pool2d(N[None],k,1,k//2)[0]
        strength=m.smooth((N.norm(dim=0)-.12)*3)
        N=norm(N)
        mu=(V*N).sum(0).abs().clamp(0,1)
        A,B,C=2*mu*N-V
        theta=t.atan2(C,A)-m.yaw
        height=m.probe.shape[2];width=m.probe.shape[3]
        horiz=(.75-theta/(2*math.pi))%1
        upper=(.6-t.asin(B.clamp(-1,1))*width/(2*math.pi*height)).clamp(.01,.99)
        refl=old(m.probe,horiz*(width-1),upper*(height-1))
        weight=(.05+.24*(1-mu)**3)*out[5]+(.095+.33*(1-mu)**4)*out[4]
        out[:3]+=strength*weight*(refl-94)
        # Prevent the inherited screen UV lookup from doubling the coat response.
        out[4:6]*=(1-.95*strength)
        return out
    m.tex=sampler;m.pose=pose
