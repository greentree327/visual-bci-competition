# Independent check of per-session glyph position: Gabor KRR (no CNN, no exp_enc2 code), cross-session transfer.
# Fit on session r with chars A at shift 0; test on session s chars B with glyph rolled by (dy,dx); best shift = pos(s)-pos(r).
import os,sys; os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, torch; torch.set_num_threads(1)
O='/home/user/work/cache/'; m=sys.argv[1]; SEED=int(sys.argv[2]); R=int(sys.argv[3]) if len(sys.argv)>3 else 6; LAM=float(sys.argv[4]) if len(sys.argv)>4 else 0.01
IMG=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32)
_d=np.load(O+'dict340.npz'); CAND=(_d['img']>=128).astype(np.float32) if _d['img'].max()>1 else _d['img'].astype(np.float32)
E=[8,16,25,33,42,50]
def feat(X): 
    Xf=X.astype(np.float32); return np.sqrt(np.stack([Xf[...,a:b].sum(-1) for a,b in zip(E[:-1],E[1:])],-1)+.375).reshape(*X.shape[:-2],-1)
def bank():
    ks=[]; 
    for sig,lam in [(2.0,5.0),(3.5,9.0)]:
        r=12; y,x=np.mgrid[-r:r+1,-r:r+1].astype(np.float32)
        for o in range(8):
            th=np.pi*o/8; u=x*np.cos(th)+y*np.sin(th); env=np.exp(-(x**2+y**2)/(2*sig**2))
            for ph in (0,np.pi/2):
                k=env*np.cos(2*np.pi*u/lam+ph); k-=k.mean(); k/=np.sqrt((k**2).sum()); ks.append(k)
    return torch.tensor(np.stack(ks).astype(np.float32))[:,None]
BK=bank(); _g=torch.exp(-torch.arange(-7,8).float()**2/(2*2.5**2)); _g/=_g.sum(); GK=(_g[:,None]*_g[None])[None,None]
def dense(imgs):
    """-> [n,48,64,64] float16: 32 linear + 16 energy, circular padding"""
    out=[]
    for i in range(0,len(imgs),128):
        x=torch.tensor(imgs[i:i+128])[:,None]; x=torch.nn.functional.pad(x,(12,12,12,12),mode='circular')
        l=torch.nn.functional.conv2d(x,BK); e=(l[:,0::2]**2+l[:,1::2]**2).sqrt()
        f=torch.cat([e,torch.tensor(imgs[i:i+128])[:,None]],1); C=f.shape[1]
        f=torch.nn.functional.conv2d(torch.nn.functional.pad(f,(7,7,7,7),mode='circular'),GK.expand(C,1,15,15),groups=C)
        out.append(f.half())
    return torch.cat(out)
def samp(Dn,dy,dx):
    """features of the glyph displaced dy down, dx right, sampled on a stride-4 grid"""
    iy=torch.tensor((np.arange(2,64,4)-dy)%64); ix=torch.tensor((np.arange(2,64,4)-dx)%64); return Dn[:,:,iy][:,:,:,ix].float().reshape(len(Dn),-1)
# sanity of the convention
t=torch.tensor(IMG[:3]); assert torch.allclose(samp(dense(np.roll(IMG[:3],(2,-3),(1,2))),0,0),samp(dense(IMG[:3]),2,-3),atol=2e-2)
Y=[]; 
for s in range(1,5):
    d=np.load(O+f'train_{m}_{s}.npz'); o=np.argsort(d['y'],kind='stable'); F=feat(d['X'][o]).reshape(2748,4,-1); F=(F-F.mean((0,1)))/(F.std((0,1))+1e-6); Y.append(F.mean(1))
Y=np.stack(Y)   # 4,2748,D
rng=np.random.default_rng(SEED); pm=rng.permutation(2748); A=np.sort(pm[:1374]); B=np.sort(pm[1374:])
def corr(P,Yt):
    P=P-P.mean(0); Yt=Yt-Yt.mean(0); return np.array([(P*Yt).sum()/np.sqrt((P**2).sum()*(Yt**2).sum()+1e-12)])
def run(tr,te,log=True):
    Dtr=dense(IMG[tr]); Ftr=samp(Dtr,0,0); del Dtr; mu=Ftr.mean(0); Ftr=Ftr-mu; K=(Ftr@Ftr.T).double(); n=len(tr)
    lam=LAM*K.diagonal().mean()
    al=torch.linalg.solve(K+lam*torch.eye(n,dtype=torch.float64),torch.tensor(Y[:,tr].transpose(1,0,2).reshape(n,-1),dtype=torch.float64)).float()
    Wt=Ftr.T@al       # F, 4*D
    Dte=dense(IMG[te]); G=np.zeros((2*R+1,2*R+1,4,4),np.float32); half=np.zeros((2,2*R+1,2*R+1,4,4),np.float32); hh=np.arange(len(te))%2
    wts=np.sqrt(np.maximum([corr(Y[s,te][hh==0],Y[s,te][hh==0]) for s in range(4)],0))  # placeholder (=1)
    for dy in range(-R,R+1):
        for dx in range(-R,R+1):
            P=((samp(Dte,dy,dx)-mu)@Wt).numpy().reshape(len(te),4,-1)
            for r in range(4):
                for s in range(4):
                    G[dy+R,dx+R,r,s]=corr(P[:,r],Y[s,te]).mean()
                    for h in (0,1): half[h,dy+R,dx+R,r,s]=corr(P[hh==h,r],Y[s,te][hh==h]).mean()
    return G,half,(mu,Wt)
def peak(g):
    i,j=np.unravel_index(g.argmax(),g.shape); out=[]
    for ax,k in ((0,i),(1,j)):
        if 0<k<g.shape[ax]-1:
            a,b,c=(g[k-1,j],g[k,j],g[k+1,j]) if ax==0 else (g[i,k-1],g[i,k],g[i,k+1]); out.append(k-R+0.5*(a-c)/(a-2*b+c))
        else: out.append(float(k-R))
    return np.array(out)   # dy,dx
def positions(G):
    Dm=np.array([[peak(G[:,:,r,s]) for s in range(4)] for r in range(4)])   # [r,s,2] = pos(s)-pos(r)
    # least squares positions with zero mean: pos(s) = mean_r Dm[r,s] - mean_{r,s'}...
    pos=np.zeros((4,2))
    for s in range(4): pos[s]=np.mean([Dm[r,s]-Dm[s,r] for r in range(4)],0)/2
    pos-=pos.mean(0); res=np.abs(Dm-(pos[None,:]-pos[:,None])).max()
    return pos,Dm,res
for nm,(tr,te) in {'fit A test B':(A,B),'fit B test A':(B,A)}.items():
    G,half,mdl=run(tr,te); pos,Dm,res=positions(G)
    print(f'{m} seed {SEED} {nm}: corr same-session @0 {np.mean([G[R,R,s,s] for s in range(4)]):.3f}; cross-session @0 {np.mean([G[R,R,r,s] for r in range(4) for s in range(4) if r!=s]):.3f} -> @best {np.mean([G[:,:,r,s].max() for r in range(4) for s in range(4) if r!=s]):.3f}; own-session peak (should be 0,0): '+' '.join('(%+.2f,%+.2f)'%tuple(Dm[s,s][::-1]) for s in range(4)))
    print('   positions (dx,dy) rel. mean: '+' '.join('s%d (%+.2f,%+.2f)'%(s+1,pos[s,1],pos[s,0]) for s in range(4))+f'  max pairwise inconsistency {res:.2f}px')
    for h in (0,1):
        p2,_,_=positions(half[h]); print(f'   test-char half {h}: '+' '.join('s%d (%+.2f,%+.2f)'%(s+1,p2[s,1],p2[s,0]) for s in range(4)))
    np.save(f'/home/user/work/exp_enc2/verify/gab_{m}_{SEED}_{nm[4]}.npy',G)
# Task-1 block vs train block of the same session: model fitted on ALL... use last model (fit B) on candidates with exp_t1 labels
mu,Wt=mdl; t=np.load('/home/user/work/exp_t1/t1_final.npz'); mi=['mice1','mice2'].index(m); Dc=dense(CAND); out=[]
for s in range(4):
    d=np.load(O+f't1_{m}_{s+1}.npz'); tr_=np.load(O+f'train_{m}_{s+1}.npz'); Ft=feat(tr_['X']); mu_s=Ft.mean(0); sd_s=Ft.std(0)+1e-6
    z=((feat(d['X'])-mu_s)/sd_s).mean(1); Yc=np.zeros((340,z.shape[1]),np.float32); Yc[t['block_assign'][mi*4+s]]=z
    g=np.zeros((2*R+1,2*R+1),np.float32)
    for dy in range(-R,R+1):
        for dx in range(-R,R+1):
            P=((samp(Dc,dy,dx)-mu)@Wt).numpy().reshape(340,4,-1)[:,s]; g[dy+R,dx+R]=corr(P,Yc).mean()
    p=peak(g); out.append('s%d (%+.2f,%+.2f) corr %.3f vs @0 %.3f'%(s+1,p[1],p[0],g.max(),g[R,R]))
print(f'{m} T1 block minus train block of the same session (dx,dy), Gabor KRR fitted on half the train chars: '+' | '.join(out))
