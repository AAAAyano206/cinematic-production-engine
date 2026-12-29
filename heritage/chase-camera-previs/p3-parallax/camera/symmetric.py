"""Material assignment in fixed vehicle XYZ. Camera pose never selects a photo."""
import cv2 as cv,numpy as np,torch as t,json
def install(m):
    P=json.loads((m.d/'end.json').read_text())
    images={}
    for i in [1,2,3,4,5]:
        if i in (1,5):
            images[i]=m.img(m.read(f'0{i}.png'))
            continue
        P[str(i)]=m.project(maps:=json.loads((m.d/'cams.json').read_text())[str(i)]).tolist()
        suffix='' if i==3 else f'0{i}'
        def mat(key):
            a=m.read(key+suffix+'.png')
            if not suffix:a=np.pad(a,[(440,159),(150,146)]+([(0,0)] if a.ndim>2 else []))
            return a
        rgb=mat('car');mask=mat('body');glass=mat('glass');paint=mat('paint')
        # Fill a narrow UV gutter once, never warp or interpolate two video frames.
        _,idx=cv.distanceTransformWithLabels((mask<125).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
        rgb=rgb[mask>=125][idx-1]
        images[i]=m.img(np.dstack([rgb,glass/255.,paint/255.]).astype('f'))
    base=m.chart;sample=m.tex
    def chart(B):
        uv=base(B)
        eye,rays=m.rays(B);ok=t.isfinite(m.coat)
        x,y,z=[o+t.where(ok,m.coat,0)*d for o,d in zip(eye,rays)]
        m.point=(x,y,z,ok)
        return uv
    def sampler(a,u,v,*args):
        if a is m.wall:
            last=a.shape[3]-1
            u=t.where(u>last-1500,last-1500*t.exp(((last-1500-u)/1500).clamp_max(0)),u)
        if a is not m.chassis:return sample(a,u,v,*args)
        x,y,z,ok=m.point
        def project(i):
            modelx=x.abs() if i in (2,4) else x
            U,V,W=[aa*modelx+b*y+c*z+d for aa,b,c,d in P[str(i)]]
            U=U/W;V=V/W
            if i in [1,5]:
                mid=768 if i==1 else 766
                bound=334 if i==1 else 323
                U=(U-mid).clamp(-bound,bound)+mid
                V=V.clamp(360,832 if i==1 else 811)
            return sample(images[i],U,V)
        flank=project(3)
        front=project(2);rear=project(4)
        # Pillars, door shuts and glazing retain a single assignment across the whole sweep.
        fade=m.smooth((x-.54)/.15)*m.smooth((2.06-z.abs())/.26)
        finish=t.lerp(t.where(z>0,front,rear),flank,fade)
        head=project(1);tail=project(5)
        cap=m.smooth((.877-x.abs())/.29)*m.smooth((z.abs()-1.80)/.29)
        cap*=m.smooth((t.where(z>0,.88,1.025)-y)*14.)
        face=t.where(z>0,head,tail)
        rgb=t.lerp(finish[:3],face,cap)
        # Underside is a dark diffuser, not an indefinite extension of the last UV row.
        lip=m.smooth((.217-y)/.059)*m.smooth((z.abs()-1.90)*9)
        rgb=t.lerp(rgb,(19.+6.*t.cos(4*x)+30*y).expand_as(rgb),lip)
        lamp=(z<-1.88)*m.sat((rgb[2]-rgb[1]-24)/45)*m.smooth((y-.665)*25)*m.smooth((.98-y)*22)
        rgb=t.where(m.liner,16.,rgb)
        return t.cat([rgb,ok[None],finish[3:]*(1-cap),lamp[None],lamp[None]*.6],0)
    m.chart=chart;m.tex=sampler
