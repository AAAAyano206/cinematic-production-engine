"""R21 side glass aperture, reproject a cabin layer behind the door in body coordinates."""
import numpy as np, cv2 as cv, torch as t
def prepare(m):
    rgb=np.pad(m.read('car.png'),[(440,159),(150,146),(0,0)])
    clear=np.zeros((1024,1536),np.uint8)
    for p in [[(648,546),(692,517),(739,500),(818,490),(835,490),(811,578),(657,580)],
              [(869,491),(917,493),(965,500),(1009,519),(1031,571),(856,576)]]:
        cv.fillConvexPoly(clear,np.array(p),255,lineType=cv.LINE_AA)
    # Empty recesses and occluded surfaces have no matching pixels in the side reference.
    coverage=cv.GaussianBlur(cv.erode(clear,np.ones((5,5),'uint8')),(5,5),1)/255
    return m.img(np.dstack((rgb,coverage,cv.GaussianBlur(clear,(5,5),1)/255)).astype('f'))
def install(m):
    import symmetric,json
    symmetric.install(m)
    image=prepare(m)
    P=m.project(json.loads((m.d/'cams.json').read_text())['3']).tolist()
    base=m.chart;sample=m.tex
    def chart(B):
        uv=base(B)
        m.shot_origin=m.rays(B)[0]
        return uv
    def sampler(a,u,v,*args):
        out=sample(a,u,v,*args)
        if a is not m.chassis:return out
        x,y,z,ok=m.point
        ex,ey,ez=m.shot_origin
        def query(X,Y,Z):
            U,V,W=[aa*X+b*Y+c*Z+d for aa,b,c,d in P]
            return sample(image,U/W,V/W,'zeros')
        glass=query(x,y,z)[4]*m.smooth((x-.54)*14)*ok
        depth=.4 if 'deep' in m.mode else .575
        scale=(ex-depth)/(ex-x).clamp_min(.2)
        inside=query(depth,ey+(y-ey)*scale,ez+(z-ez)*scale)
        gap=m.gpu([63.,57.,51.])[:,None,None]-(y<1.118)*19.
        car=t.lerp(gap,inside[:3],inside[3])
        out[:3]=t.lerp(out[:3],car,glass)
        out[4]=t.maximum(out[4],glass*.68)
        return out
    m.chart=chart;m.tex=sampler
