"""An independent long lens aimed at the front hub. Do not enlarge a rendered video."""
import render as m
import numpy as np,math
from pathlib import Path
import json
old=m.pose
def pose(i):
 P,B,p=old(i)
 # Track the car in azimuth. This isolates yaw about the steering knuckle.
 center=m.xy(P,np.array([.8655,.42,1.40]))
 zoom=2.45+.18*math.sin(i/120.*1.35)
 target=np.array([493+72*math.cos(i/120*1.6),415])
 dx,dy=target-zoom*center
 lens=np.array([[zoom,0,dx],[0,zoom,dy],[0,0,1]])
 return lens@P,lens@B,p
m.pose=pose
m.xx,m.yy=m.x[:570,:570],m.y[:570,:570]
m.run()
