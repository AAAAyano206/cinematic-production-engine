"""Differentiable multistart contour registration on unlabelled crops. No hub coordinates used."""
from pathlib import Path
import torch as t,torch.nn.functional as F,numpy as np,json,sys,time
d=Path(__file__).resolve().parent
seed=int(sys.argv[1]); t.manual_seed(seed); t.set_default_device('cuda')
start=time.perf_counter()
rows=json.loads((d/'init.json').read_text())
im=t.tensor(np.load(d/'gray.npy'),dtype=t.float32)[:,None]/255.
B=t.tensor([r['basis']for r in rows],dtype=t.float32)
n=len(rows);N=192
a=t.arange(160)*np.pi/80
u=t.stack([a.cos(),a.sin()],1)
q=t.rand(n,N,5)*2-1;q[:,0]=0;q.requires_grad_()
def loss(q,x,span):
    c=q[:,:,:2]*31
    stretch=1+q[:,:,2:4]*.17
    delta=q[:,:,4:]*.19
    uv=(u@B)[:,None]*stretch[:,:,None]
    X,Y=uv.unbind(-1)
    v=t.stack([X*delta.cos()-Y*delta.sin(),Y*delta.cos()+X*delta.sin()],-1)
    inside=v-v/v.norm(dim=-1,keepdim=True)*span
    outside=v+v/v.norm(dim=-1,keepdim=True)*span
    grid=t.cat([inside,outside],2)+c[:,:,None]
    inner,outer=F.grid_sample(x,grid/144,align_corners=True)[:,0].chunk(2,-1)
    response=((inner-outer)*4).tanh().mean(-1)
    return response-.016*q.square().mean(-1)
for scale,span,lr,iters in [(9,4,.074,65),(5,2.6,.033,55),(1,1.5,.009,45)]:
    x=F.avg_pool2d(im,scale,1,scale//2)
    opt=t.optim.Adam([q],lr=lr)
    for i in range(iters):
        opt.zero_grad();(-loss(q,x,span).sum()).backward();opt.step()
        with t.no_grad(): q.clamp_(-1.25,1.25)
with t.no_grad():
    score=loss(q,x,span)
    pick=score.argmax(1)
    for i,r in enumerate(rows):
        h=q[i,pick[i]]
        r.update(xy=(h[:2]*31+t.tensor(r['origin'])).tolist(),score=float(score[i,pick[i]]),stretch=(1+h[2:4]*.17).tolist(),angle=float(h[4]*.19))
rec=dict(gpu=t.cuda.get_device_name(),torch=t.__version__,seed=seed,rows=rows,seconds=time.perf_counter()-start)
(d/f'edges-{seed}.json').write_text(json.dumps(rec,indent=2)+'\n')
