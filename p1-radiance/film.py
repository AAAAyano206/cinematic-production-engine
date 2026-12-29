from fit import *
import hashlib,subprocess,imageio_ffmpeg,math,gzip

def path(j,w,arc):
    # A fixed 4:3 sensor. The orbit deliberately shows the narrow spaces beside parked cars.
    u=j/480.
    phi=math.radians((42-66*u) if arc else (13-360*u))
    eye=np.array([-.10+3.68*math.sin(phi),.94+.11*math.cos(phi),.26+3.94*math.cos(phi)])
    if arc:eye=np.array([-.10+4.18*math.sin(phi),.90+.09*math.cos(phi),.26+4.04*math.cos(phi)])
    target=np.array([-.1,.22,.26])
    if arc==6:
        from framing import design
        eye,target=design()[0][j],design()[1][j]
    elif arc>=2:
        from course import aim
        eye,target=aim(j,arc)
    z=target-eye;z/=np.linalg.norm(z)
    x=np.cross(z,[0.,1.,0.]);x/=np.linalg.norm(x)
    y=np.cross(z,x); R=np.stack([x,y,z])
    V=np.eye(4);V[:3,:3]=R;V[:3,3]=-R@eye
    f=(.665 if arc else .61)*w
    if arc>=2:f=(.675 if arc in (2,5) else .775)*w
    if arc==6:f=design()[2]*w
    return X(V),X([[f,0,w/2],[0,f,w*.375],[0,0,1]])
def restore(key,b):
    ck=t.load(Path('out')/key/'state.pt',weights_only=True,map_location=D)
    look=None
    if ck['mode']:
        b={'samples':ck['s']['xyz'].cpu().numpy()}
        from look import Look
        look=Look(b,ck['mode']).to(D);look.load_state_dict(ck['look'])
    s=ck['s']
    def project(v,k,w):
        rgb=look(s,v) if look else None
        x,a=draw(s,v,k,w,rgb)
        return x,a
    return project
def encode(p,w):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{w*3//4}','-r','120','-i','-','-an','-c:v','libx264','-threads','5','-pix_fmt','yuv420p','-preset','veryfast','-crf','15','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
@t.no_grad()
def produce(key,tag,arc=0,w=1024):
    b=np.load('base.npz');dest=Path('out')/tag;dest.mkdir(exist_ok=True);(dest/'details').mkdir(exist_ok=True)
    proj=restore(key,b)
    f=encode(dest/'normal.mp4',w)
    seq=[];pics=[]
    tic=time.monotonic()
    for j in range(480):
        v,k=path(j,w,arc);z,a=proj(v,k,w)
        frame=(z.clamp(0,1)*255+.5).byte().cpu().numpy()
        u=frame.tobytes();f.stdin.write(u)
        seq.append(dict(index=j,view=v.tolist(),K=k.tolist(),sha256=hashlib.sha256(u).hexdigest(),sparse=float((a<.5).float().mean())))
        if j in range(0,480,48):
            cv.imwrite(str(dest/'details'/f'{j//48+480:04}.jpg'),frame[:,:,::-1],[1,97])
        if j%80==0:pics.append(cv.resize(frame[:,:,::-1],(448,336),interpolation=cv.INTER_AREA))
    f.stdin.close();assert not f.wait()
    assert len(set(k['sha256'] for k in seq))==480
    cv.imwrite(str(dest/'six.jpg'),np.vstack([np.hstack(pics[:3]),np.hstack(pics[3:])]),[1,94])
    (dest/'frames.json.gz').write_bytes(gzip.compress(json.dumps(seq).encode(),mtime=0))
    (dest/'render.json').write_text(json.dumps(dict(key=key,arc=arc,width=w,height=w*3//4,seconds=time.monotonic()-tic,mean_sparse=np.mean([k['sparse']for k in seq])),indent=2)+'\n')
    print(tag,seq[0]['sparse'],time.monotonic()-tic)
if __name__=='__main__':produce(*sys.argv[1:3],*map(int,sys.argv[3:]))
