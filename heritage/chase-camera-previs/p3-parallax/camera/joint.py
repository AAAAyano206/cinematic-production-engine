"""Use the same rays for shell opening, tire and lining instead of a second projected foreground test."""
import inspect,numpy as np,torch as t
def install(m,shell,axle):
    def chart(B):
        eye,rays=m.rays(B)
        near,far=shell._bounds(eye,rays)
        first=near.clamp_min(0)
        valid=(first<far)&(far>0)
        x,y,z=[o+d*first for o,d in zip(eye,rays)]
        r=((z.abs()-1.4)/shell.ARCH_WIDTH)**2+((y-shell.FLOOR)/shell.ARCH_HEIGHT)**2
        lining=(r<1)&valid
        m.liner=lining
        m.coat=t.where(valid & ~lining,first,t.inf)
        u,v,w=[a*x+b*y+c*z+e for a,b,c,e in m.P0.tolist()]
        return t.where(valid,u/w,-2048),t.where(valid,v/w,-2048)
    m.chart=chart
    # Preserve a dark recess across the aperture. Never sample body pixels from its far edge.
    old=m.tex
    def tex(a,u,v,*args):
        out=old(a,u,v,*args)
        if a is m.chassis:
            out[:3]=t.where(m.liner,16.,out[:3])
            out[3]=t.where(m.liner,1.,out[3])
            out[4:]=t.where(m.liner,0.,out[4:])
        return out
    m.tex=tex
    src=inspect.getsource(axle._wheel)
    i=src.index('    arch = ');j=src.index('    roi = ',i)
    src=src[:i]+'''    arch=m.coat[block]
    alpha*=1-m.smooth((depth-arch+.003)*115.)
'''+src[j:]
    exec(compile(src,'common-depth','exec'),axle.__dict__)
    axle.install(m)
