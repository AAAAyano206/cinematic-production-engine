"""GPU triangle z-buffer from Artec 3D Car Body (CC BY). Read the companion attribution before use."""
from cuda.bindings import nvrtc
import torch as t, numpy as np,ctypes as C
from hashlib import sha256
src=b"""
extern "C" __global__ void raster(const float* verts, const int* faces, int n, float* depth){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if (i>=n) return;
 const float *p=verts+3*faces[3*i],*q=verts+3*faces[3*i+1],*r=verts+3*faces[3*i+2];
 float a=p[0]/p[2],b=p[1]/p[2],c=q[0]/q[2],d=q[1]/q[2],e=r[0]/r[2],f=r[1]/r[2];
 float div=(d-f)*(a-e)+(e-c)*(b-f);
 if(fabsf(div)<1e-8f)return;
 int x0=max(0,(int)ceilf(fminf(a,fminf(c,e)))),x1=min(1279,(int)floorf(fmaxf(a,fmaxf(c,e))));
 int y0=max(0,(int)ceilf(fminf(b,fminf(d,f)))),y1=min(719,(int)floorf(fmaxf(b,fmaxf(d,f))));
 for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
  float u=((d-f)*(x-e)+(e-c)*(y-f))/div,v=((f-b)*(x-e)+(a-e)*(y-f))/div,w=1.f-u-v;
  if(u>=-.00002f&&v>=-.00002f&&w>=-.00002f) {
    float z=1.f/(u/p[2]+v/q[2]+w/r[2]);
    atomicMin((unsigned int*)(depth+1280*y+x),__float_as_uint(z));
  }
 }
}
"""
def kernel():
    def check(result):
        assert int(result[0])==0,result[0]
        return result[1] if len(result)>1 else None
    prog=check(nvrtc.nvrtcCreateProgram(src,b'depth.cu',0,[],[]))
    check(nvrtc.nvrtcCompileProgram(prog,1,[b'--gpu-architecture=compute_120']))
    ptx=bytearray(check(nvrtc.nvrtcGetPTXSize(prog)))
    check(nvrtc.nvrtcGetPTX(prog,ptx))
    driver=C.CDLL('libcuda.so.1')
    mod=C.c_void_p();fn=C.c_void_p()
    assert not driver.cuModuleLoadData(C.byref(mod),C.c_char_p(bytes(ptx)))
    assert not driver.cuModuleGetFunction(C.byref(fn),mod,b'raster')
    def call(v,f,out):
        args=[C.c_void_p(v.data_ptr()),C.c_void_p(f.data_ptr()),C.c_int(len(f)),C.c_void_p(out.data_ptr())]
        params=(C.c_void_p*4)(*[C.addressof(a)for a in args])
        assert not driver.cuLaunchKernel(fn,(len(f)+255)//256,1,1,256,1,1,0,C.c_void_p(t.cuda.current_stream().cuda_stream),params,None)
    return call
def read(path):
    assert sha256(path.read_bytes()).hexdigest()=='a68a1c99c4b95f65536e8cc76455405c863bf4c3561948601cb97aa0fe970919'
    with open(path,'rb')as f:
        while not f.readline().startswith(b'end_header'):pass
        v=np.fromfile(f,'<f4',1056181*3).reshape(-1,3)
        faces=np.fromfile(f,np.dtype([('n','u1'),('tri','<i4',3)]),2110072)
    assert (faces['n']==3).all()
    # Rescale the donor car once at load time. Same XYZ for all viewing angles.
    a,b,c=v.T;z=np.interp(a,[-2441,-1260,1580,2441],[-2.30,-1.40,1.4,2.30])
    h=(c+642.+a*.012)*.000997+.158
    return np.stack((b*.001,h,z,np.ones_like(z)),1).astype('f'),faces['tri'].copy()
def install(m,axle,joint,shell):
    joint.install(m,shell,axle)
    if 'hull' in m.mode:
        with np.load(m.d/'hull.npz') as a:vertices,faces=a['v'],a['f']
    else:vertices,faces=read(m.d/'body.ply')
    v=m.gpu(vertices);f=t.as_tensor(faces,device='cuda').contiguous()
    draw=kernel()
    def chart(B):
        zbuf=t.full_like(m.x,t.inf)
        uvz=(v@m.gpu(B.T.copy())).contiguous()
        draw(uvz,f,zbuf)
        eye,ray=m.rays(B)
        ok=t.isfinite(zbuf)
        zsafe=t.where(ok,zbuf,0.)
        x,y,z=[o+d*zsafe for o,d in zip(eye,ray)]
        m.coat=zbuf
        m.liner=(y<.718)&((z.abs()-1.4).abs()<.42)&(x<.67)&ok
        u,vv,w=[a*x+b*y+c*z+e for a,b,c,e in m.P0.tolist()]
        return t.where(ok,u/w,-2048),t.where(ok,vv/w,-2048)
    m.chart=chart
