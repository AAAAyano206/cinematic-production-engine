"""Register the new driver behind the near window, outside paint and trim."""
from pathlib import Path
import numpy as np,cv2 as cv,sys
d=Path(sys.argv[1]);a=cv.resize(cv.imread(str(Path(__file__).with_name('driver.png'))),(512,768),interpolation=3)
for i,(x,y,poly) in enumerate([
 (596,402,[(283,106),(315,85),(352,84),(365,151),(312,160),(309,144),(283,137)]),
 (452,400,[(278,129),(304,104),(379,94),(358,178),(272,180)]),
 (284,400,[(258,122),(285,104),(333,98),(301,169),(254,169)])],2):
 m=np.zeros((256,512),np.uint8);cv.fillPoly(m,[np.int32(poly)],255)
 alpha=cv.GaussianBlur(m,(7,7),1.2)[...,None]/255
 car=cv.imread(str(d/f'copper0{i}.png'));roi=car[y:y+256,x:x+512]
 roi[:]=np.rint(roi*(1-alpha)+a[256*(i-2):256*(i-1)]*alpha)
 cv.imwrite(str(d/f'bronze0{i}.png'),car)
