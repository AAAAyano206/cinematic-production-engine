"""Monotonic field calibration. No reflected copies at airport boundaries."""
from pathlib import Path
import sys,cv2 as c,numpy as np,hashlib
src=Path(sys.argv[1]);assert hashlib.sha256(src.read_bytes()).hexdigest()=='a23cbaa03a1407b008918fd6edcd2be55cc7f3ba8fc9f930eed0ed677b1fae45'
a=c.imread(str(src),-1)
# Continuous ray spacing beyond the central hangar, unique azimuth over 288 m.
x=(np.arange(12096)/42.-176).astype('f')
g=x.clip(-29,29);angle=np.arctan(g/28)+(x-g)*28/(28**2+29**2)
u=(1416/1800+angle/(2*np.pi))*8192
v=(.5-np.arctan2((896-np.arange(896)[:,None])/56.-2.84,np.hypot(g,28.))/np.pi)*4096
plate=c.remap(a,np.broadcast_to(u,v.shape).astype('f'),v.astype('f'),c.INTER_CUBIC,borderMode=c.BORDER_WRAP).clip(0)
c.imwrite(str(Path(sys.argv[2])/'field.jpg'),np.uint8(255*(plate/(plate+.73))**(1/2.2)),[1,96])
