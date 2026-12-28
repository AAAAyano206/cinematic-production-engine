"""Figure 7, 612x408. Approximate landmarks, no EXIF, principal point fixed.
The bottom two groups are NOT used to fit. They test only parts in the same image.
"""
import numpy as np,cv2 as cv,json
anchors=[
('front hub',1.458,-.905,.330,194,275),('rear hub',-1.332,-.885,.334,105,183),
('windscreen lower R',1.127,-.726,.957,201,117),('windscreen lower L',1.126,.724,.96,439,109),
('windscreen upper R',.343,-.583,1.338,186,44),('windscreen upper L',.342,.579,1.34,339,45),
('front plate',2.434,0,.472,482,282),('upper grille',2.369,0,.679,472,217)]
controls=[('near mirror',.92,-.995,.981,149,106),('RH beam',2.097,-.653,.707,288,213),
('near side intake',2.165,-.727,.365,286,307),('lower plate rim',2.434,0,.395,482,304),
('far intake edge',2.256,.63,.27,563,297)]
p=np.array([v[1:] for v in anchors+controls],np.float64)
m=len(anchors)
def solve(f):
    k=np.array([[float(f),0,306],[0,f,204],[0,0,1.]])
    success,a,b=cv.solvePnP(p[:m,:3].copy(),p[:m,3:].copy(),k,None,flags=cv.SOLVEPNP_SQPNP)
    a,b=cv.solvePnPRefineLM(p[:m,:3].copy(),p[:m,3:].copy(),k,None,a,b)
    pts=cv.projectPoints(p[:,:3].copy(),a,b,k,None)[0][:,0]
    r=cv.Rodrigues(a)[0];eye=-r.T@b
    tr=np.eye(4);tr[:3,:3]=r.T@np.diag([1,-1,-1]);tr[:3,3]=eye[:,0]
    e=np.linalg.norm(pts-p[:,3:],axis=1)
    return dict(focal_px=f,lens_mm=f*36/612,pose=tr.tolist(),fit_rms=float(np.mean(e[:m]**2)**.5),check_rms=float(np.mean(e[m:]**2)**.5),points=[(n[0],list(t),float(d)) for n,t,d in zip(anchors+controls,pts,e)])
best=min((solve(f) for f in range(300,1101)),key=lambda x:x['fit_rms'])
print(json.dumps(best,indent=2))
