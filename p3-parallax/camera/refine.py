"""Build the symmetric gutter experiment from a frozen atlas. No time-varying masks."""
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'atlas.py').read_text()
s=s.replace('def project(i):','def project(i):\n            modelx=x.abs() if i in (2,4) else x').replace('aa*x+b*y+c*z+d','aa*modelx+b*y+c*z+d')
s=s.replace('V=V.clamp(360,813 if i==1 else 789)','V=V.clamp(360,832 if i==1 else 811)')
s=s.replace('cap=m.smooth((.84-x.abs())/.18)*m.smooth((z.abs()-1.99)/.18)','cap=m.smooth((.877-x.abs())/.29)*m.smooth((z.abs()-1.80)/.29)')
s=s.replace("fade=m.smooth((x-.54)/.15)*m.smooth((1.97-z.abs())/.23)","fade=m.smooth((x-.54)/.15)*m.smooth((2.06-z.abs())/.26)")
s=s.replace('rgb=t.lerp(finish[:3],face,cap)','''rgb=t.lerp(finish[:3],face,cap)
        # Underside is a dark diffuser, not an indefinite extension of the last UV row.
        lip=m.smooth((.217-y)/.059)*m.smooth((z.abs()-1.90)*9)
        rgb=t.lerp(rgb,(19.+6.*t.cos(4*x)+30*y).expand_as(rgb),lip)''')
(p/'symmetric.py').write_text(s)
