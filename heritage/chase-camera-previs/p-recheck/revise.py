"""Rebuild R14 from the R13 patches. Contact history capped at current rear axle position."""
from pathlib import Path
r=Path(__file__).resolve().parent
src=(r/'ladder.py').read_text()
a=src.index('    code=code.replace("localZ)')
b=src.index('    code=code.replace("haze',a)
src=src[:a]+'''    start=code.index('    for a0 in trails:')
    end=code.index('    # Nominal',start)
    code=code[:start]+"""    for a0,lateral in zip(trails,(-.86,.86)):
        off,burn=tex(a0,400+gx*100,gy*0)
        # Each contact advances along world X. Do not show rubber before it is laid.
        behind=X-1.4*c-lateral*s-gx
        profile=t.exp(-sq((gy-off)/.087))
        touched=smooth((behind-.012)/.26)
        pigment=.32*profile*burn*touched*sat(.65+grain*.017)
        street*=1-pigment
""" +code[end:]
''' +src[b:]
(r/'contacttime.py').write_text(src)
src=(r/'rail.py').read_text().replace('import ladder as markers','import contacttime as markers').replace('    Q=m.project(args)','''    # Gentle arc, settled during the steering unwind; keep the wheel reference.
    if m.stage==2:
        u=max(0,min(1,(time-1.62)/2.12))
        theta=az+tracking*(u*u*(3-2*u)*9-2*math.sin(min(1,time/.54)*math.pi*.5))
        args[0]=theta
        args[1]=16.4+.84*math.cos(.84*time)
    Q=m.project(args)''').replace("    Q=K@Q","""    if m.stage==2:
        K[0,2]+=62*math.cos(time*.95+.18)
    Q=K@Q""")
(r/'arc.py').write_text(src)
