from pathlib import Path
from repair import render_spokes
import numpy as np
import json
record = json.loads(Path(__file__).with_name('receipt.json').read_text())
assert record['track_detection_ratio']==1 and record['frames']==144
def coverage(phase,exposure):
    _,mask=render_spokes((224,224),(112,112),82,phase,exposure,np.array([96,96,96],np.float32))
    assert np.isfinite(mask).all() and 0<=mask.min()<=mask.max()<=1.00001
    return mask
a,b,c = coverage(0,0),coverage(.3,0),coverage(0,1.2)
assert np.mean(abs(a-b))>.01
assert c.std()<a.std()
assert np.max(abs(a-coverage(2*np.pi,0)))<.001
print('Phase, full rotation, shutter integration passed. Std',a.std(),c.std())
