"""Synchronized steering observation using the P3.6 clock with the front R115 view."""
import render as m
import grip2 as grip, inspect
import numpy as np
base=m.pose
def pose(i):
    P,B,meta=base(i)
    # Anchor in the window. Lens sees the driver through the windscreen,
    # and its lower edge is above both wheel arches.
    c=m.xy(B,[.68,1.112,.43]);z=4.42
    K=np.array([[z,0,711-z*c[0]],[0,z,343-z*c[1]],[0,0,1.]])
    return K@P,K@B,meta
m.pose=pose
code=inspect.getsource(m.render)
code=code.replace("for j in ([0] if mode==\"macro\" else [0,1]):","for j in []:")
assert 'for j in []:' in code
exec(compile(code,'window','exec'),m.__dict__)
grip.install(m)
m.run()
