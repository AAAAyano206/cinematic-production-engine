"""Joint RGB-D scene fit. No image lookup in the renderer."""
from pathlib import Path
import numpy as np,cv2 as cv,json,sys,time,torch as t,gsplat
from torch import nn
cv.setNumThreads(1);t.set_num_threads(2)
D='cuda'
def X(v):return t.as_tensor(v,device=D,dtype=t.float32)
def cams(data,width):
    K=X(data['ks']).clone();K[:,:2]*=width/1920
    # gsplat uses pixel centers at +0.5
    K[:,:2,2]+=.5*width/1920
    return t.linalg.inv(X(data['poses'])).contiguous(),K

def load(name,w):
    f='cap/frame_'+name+'.jpg'
    return t.as_tensor(cv.resize(cv.imread(f,129),(w,w*3//4),interpolation=cv.INTER_AREA)[:,:,::-1].copy(),device=D)

def depth(name):
    d=cv.imread('cap/depth_'+name+'.png',-1)*.001
    c=cv.imread('cap/conf_'+name+'.png',-1)
    return X(d),X((c==2)&(d>.55)&(d<5.5))

def draw(s,V,K,w,rgb=None,mode='RGB'):
    out,a,i=gsplat.rasterization(s['xyz'],s['q'],s['r'].exp(),s['a'].sigmoid(),s['rgb'] if rgb is None else rgb,
       V[None].contiguous(),K[None].contiguous(),w,3*w//4,packed=True,near_plane=.12,far_plane=32.,render_mode=mode,
       rasterize_mode='antialiased')
    return out[0]+(1-a[0])*X([.48,.5,.52]+([0.] if mode!='RGB' else [])),a[0,:,:,0]

def fresh(b):
    x=X(b['samples']); n=len(x)
    return dict(xyz=x[:,:3],rgb=x[:,3:6],r=(x[:,6:7]*.005+.002).log().repeat(1,3),a=X(np.full(n,-.6)),q=X([[1,0,0,0]]).repeat(n,1))
def psnr(x,y):return float(-10*t.log10(((x.clamp(0,1)-y)**2).mean().clamp_min(1e-9)))
def delta(p):
    # Small rotation, expressed via the Cayley transform.
    x,y,z=p[3:].unbind();o=x*0
    a=t.stack([o,-z,y,z,o,-x,-y,x,o]).reshape(3,3)*.5
    I=t.eye(3,device=D)
    return t.cat((t.cat([t.linalg.solve(I-a,I+a),p[:3,None]],1),X([[0,0,0,1]])))
def run(key,steps,width,geo,adjust,part=0,seed=2912):
    rng=np.random.default_rng(seed);t.manual_seed(seed)
    start=time.monotonic();b=np.load('align.npz' if key.startswith('ba') else 'base.npz');V,K=cams(b,width)
    train=np.flatnonzero(b['group']==0);dev=np.flatnonzero(b['group']==1)
    frames={i:load(b['ids'][i],width) for i in np.r_[train,dev]}
    dep={i:depth(b['ids'][i]) for i in train} if geo else {}
    s={k:nn.Parameter(v.clone().contiguous()) for k,v in fresh(b).items()}
    ref=s['xyz'].detach().clone()
    par=nn.Parameter(t.zeros(len(V),6,device=D))
    lr=dict(xyz=.0013,r=.014,q=.003,a=.025,rgb=.012)
    groups=[dict(params=[v],lr=lr[k])for k,v in s.items()]
    if adjust:groups.append(dict(params=[par],lr=.00055))
    look=None
    if part:
        from look import Look
        look=Look(b,part).to(D);groups+=look.rates()
    opt=t.optim.Adam(groups,fused=True)
    dest=Path('out')/key; dest.mkdir(exist_ok=True)
    ledger=dict(key=key,seed=seed,steps=steps,width=width,depth=geo,pose=adjust,look=part,torch=str(t.__version__),gsplat=gsplat.__version__,n=len(ref),trace=[])
    def render(i,train_mode):
        v=delta(par[i])@V[i] if adjust and train_mode else V[i]
        rgb=look(s,v) if look else None
        return draw(s,v,K[i],width,rgb,'RGB+ED' if geo and train_mode else 'RGB')
    @t.no_grad()
    def devset(j):
        scores={}; pics=[]
        for i in dev:
            z,a=render(i,False); y=frames[i].float()/255.
            scores[str(b['ids'][i])]=round(psnr(z,y),3)
            pics.append(cv.resize((z.clamp(0,1)*255).byte().cpu().numpy()[:,:,::-1],(320,240),interpolation=cv.INTER_AREA))
        e=dict(step=j,dev=scores,mean=float(np.mean(list(scores.values()))),seconds=round(time.monotonic()-start,2))
        print(j,e['mean'],e['seconds'],flush=True);ledger['trace'].append(e)
        cv.imwrite(str(dest/f'dev{j}.jpg'),np.vstack([np.hstack(pics[i:i+4]) for i in range(0,12,4)]))
        (dest/'fit.json').write_text(json.dumps(ledger,indent=1)+'\n')
    devset(0)
    for j in range(steps):
        if not j%len(train):rng.shuffle(train)
        i=train[j%len(train)];opt.zero_grad(set_to_none=True)
        z,a=render(i,True);err=z[:,:,:3]-frames[i].float()/255
        loss=(err.square()+1e-5).sqrt().mean()+.012*(1-a).mean()
        if geo:
            d,m=dep[i]
            d_hat=t.nn.functional.interpolate(z[None,None,:,:,3],size=d.shape,mode='bilinear',align_corners=False)[0,0]
            loss+=geo*((d_hat-d).abs().clamp_max(.28)*m).sum()/m.sum().clamp_min(10)
        if adjust:loss+=.10*par[i].square().mean()
        if look:loss+=look.reg()
        loss.backward();opt.step()
        with t.no_grad():
            s['r'].clamp_(-7,-1.45);s['rgb'].clamp_(0,1);s['a'].clamp_(-6,6)
            if geo:s['xyz'].copy_(ref+(s['xyz']-ref).clamp(-.065,.065))
            if adjust:par.clamp_(-.045,.045)
            if j+1 in (int(.63*steps),int(.88*steps)):
                for g in opt.param_groups:g['lr']*=.36
        if j+1 in (300,1200,steps):devset(j+1)
    t.save(dict(s={k:v.detach() for k,v in s.items()},pose=par.detach(),mode=part,look=look.state_dict() if look else None),dest/'state.pt')
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),*map(int,sys.argv[6:]))
