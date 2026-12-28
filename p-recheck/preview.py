"""Render at the physical capture cadence. Keep the original 120 fps track unchanged."""
import sys
from pathlib import Path
import wet as m
import math
d=Path(__file__).parent
# Use the published renderer except shutter, a single rotating valve/weight and time grid.
def variant(source):
 s=source.replace('T=frame_id/120.', 'T=frame_id/60.').replace('range(480)','range(240)').replace("'120'","'60'")
 assert 'T=frame_id/60.' in s and "range(240)" in s
 s=s.replace("sh=min(.00825,sh*(11.5/v)**.42)","sh=min(.0166,sh)").replace("n=11 if stage>=4 else 3","n=25")
 s=s.replace("spoke=spoke.reshape(3,n,224,224).mean(1)",'''spoke=spoke.reshape(3,n,224,224)
 if mode=='weight':
    # A valve stem and adjacent shallow balancing weight in wheel coordinates.
    # Neither changes the mechanical rotation or the number of spoke groups.
    stem=sat((4.-(sq(ux-59)+sq(vy))**.5)*1.3)
    metal=sat((2.6-(ux-65).abs())*2)*sat((10-vy.abs())*2)
    spoke=spoke*(1-.84*stem)+metal*58.
 spoke=spoke.mean(1)''')
 return s
if __name__=='__main__':
 s=variant((d/'wet.py').read_text())
 exec(compile(s,str(d/'wet.py'),'exec'),{'__name__':'__main__','__file__':str(d/'wet.py')})
