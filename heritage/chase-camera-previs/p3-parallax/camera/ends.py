"""End-cap texturing uses fixed per-vertex world coordinates regardless of shot."""
import torch as t,numpy as np,json
def install(m):
    k=1 if m.view==2 else 5;sgn=1 if k==1 else -1
    P=json.loads((m.d/'end.json').read_text())[str(k)]
    color=m.img(m.read(f'0{k}.png'))
    chart0=m.chart;sample=m.tex
    def chart(B):
        uv=chart0(B)
        eye,rays=m.rays(B)
        ok=t.isfinite(m.coat)
        x,y,z=[o+t.where(ok,m.coat,0)*d for o,d in zip(eye,rays)]
        station=sgn*z
        u,v,w=[a*x+b*y+c*z+e for a,b,c,e in P]
        # The material boundary is fixed on the shell; there is no camera-dependent crossfade.
        width=m.smooth((.891-x.abs())*13)
        mask=width*m.smooth((station-1.96)*8)*m.smooth((y-.115)*17)*m.smooth(((.89 if k==1 else .99)-y)*11)
        m.tip=(u/w,v/w,mask*ok)
        return uv
    def sampler(a,u,v,*args):
        if a is m.wall:
            last=a.shape[3]-1
            u=t.where(u>last-1500,last-1500*t.exp(((last-1500-u)/1500).clamp_max(0)),u)
        out=sample(a,u,v,*args)
        if a is m.chassis:
            x,y,mask=m.tip
            c=sample(color,x,y)
            out[:3]=t.lerp(out[:3],c,mask)
            out[3]=t.maximum(out[3],mask)
            if k==5:
                lamp=m.sat((c[2]-c[1]-24)/48)*m.smooth((y-502)*.1)*m.smooth((600-y)*.1)
                out[6]=t.lerp(out[6],lamp,mask)
        return out
    m.chart=chart;m.tex=sampler
