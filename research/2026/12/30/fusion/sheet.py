import cv2 as cv,sys,numpy as np
cv.setNumThreads(1)
out,*paths=sys.argv[1:]
rows=[]
for p in paths:
    c=cv.VideoCapture(p)
    stride=c.get(cv.CAP_PROP_FPS)/24
    frames=[]
    for f in range(round(96*stride)):
        ok=c.grab()
        if f in [round(j*stride) for j in [21,23,38,41,46,58,71,75,81,95]]:
            assert ok
            x=cv.resize(c.retrieve()[1],(288,162),interpolation=cv.INTER_AREA)
            cv.putText(x,str(round(f/stride)),(4,19),0,.55,(0,210,255),1,cv.LINE_AA)
            frames.append(x)
    c.release()
    rows.extend([np.hstack(frames[:5]),np.hstack(frames[5:])])
assert cv.imwrite(out,np.vstack(rows))
