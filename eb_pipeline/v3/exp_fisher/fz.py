import numpy as np, torch, sys
torch.set_num_threads(2)
W='/home/user/work/'
U_ocf=np.load(W+'exp_t3/U.npy').astype(np.float32)
def shrink(S,g): return (1-g)*S+g*np.diag(np.diag(S))
def eigh(A):
    e,v=torch.linalg.eigh(torch.tensor(A,dtype=torch.float64)); return e.numpy(),v.numpy()
def noise(blocks):
    p=blocks[0].shape[-1];E=np.zeros((p,p));n=k=0
    for s in blocks:
        r=(s-s.mean(1,keepdims=True)).reshape(-1,p).astype(np.float64);E+=r.T@r;n+=s.shape[0]*s.shape[1];k+=s.shape[0]
    return E/(n-k)
def sink(ll,T,it=40):
    lp=torch.tensor(ll/T,dtype=torch.float32);lp-=lp.max()
    for _ in range(it):
        lp=lp-torch.logsumexp(lp,1,keepdim=True);lp=lp-torch.logsumexp(lp,0,keepdim=True)
    return torch.exp(lp-torch.logsumexp(lp,1,keepdim=True)).numpy()
def calib(Yz,Mz,fit,nv):
    Mc=Mz[fit]-Mz[fit].mean(0);Yc=Yz[fit]-Yz[fit].mean(0)
    b=(Mc*Yc).mean(0)/np.maximum((Mc**2).mean(0),1e-6);a=Yz[fit].mean(0)-b*Mz[fit].mean(0)
    H=np.maximum(((a+Mz[fit]*b-Yz[fit])**2).mean(0)-nv,0);return a,b,H
def ll_diag(Yz,Mz,a,b,var):
    M=a+Mz*b;iv=1/var
    return (Yz*iv)@M.T-0.5*((M**2)*iv).sum(1)[None]
def metrics(ll,ev,Ts=(1.0,1.5,2.0,3.0)):
    idx=np.arange(len(ll));out={'top1':(ll.argmax(1)==idx)[ev].mean()}
    best=(-1,)
    for T in Ts:
        P=sink(ll,T);sa=(P.argmax(1)==idx)[ev].mean();pr=(P@U_ocf.T).argmax(1);u=U_ocf[idx,pr][ev].mean()
        if sa>best[0]: best=(sa,T,u)
    out['sk']=best[0];out['T']=best[1];out['util']=best[2];return out
for m in sys.argv[1:]:
    Z=np.load(W+f'exp_enc/zc/Z_{m}_b5.npy');Y=Z[3].mean(1).astype(np.float64)
    d=np.load(W+f'exp_gpu/s4blind_{m}.npz');g=d['b5_shift'][:,:,4].astype(np.float32)
    zm=Z[3].mean(1);err=((g-zm[None,None])**2).mean((2,3));i,j=np.unravel_index(err.argmin(),err.shape)
    Mu=g[i,j].astype(np.float64);del g;print(m,'cell dy,dx',i-3,j-3,flush=True)
    b13=[Z[s] for s in range(3)];S13=noise(b13);Vt=noise([Z[3]]);p=Y.shape[1]
    rng=np.random.default_rng(0);perm=rng.permutation(2748);halves=[perm[:1374],perm[1374:]]
    allc=np.arange(2748)
    # coordinate systems
    ev0,U0=eigh(shrink(S13,.3))                      # user's v40 basis
    Sig=shrink(S13,.3)/4;e,v=eigh(Sig);e=np.maximum(e,max(1e-4*e.mean(),1e-8));Sih=(v/np.sqrt(e))@v.T
    cm=np.mean([b.mean(1) for b in b13],0).astype(np.float64);dm=cm-cm.mean(0)
    ef,vf=eigh(Sih@(12*dm.T@dm)@Sih);o=np.argsort(ef)[::-1];vf=vf[:,o]
    print(' fisher evals top/median/min',ef[o][[0,p//2,-1]].round(2))
    res={}
    def run(name,fn):
        # honest: fit on half A, evaluate rows of half B (2748-way), averaged over both directions; plus in-sample (fit=eval=all)
        hs=[metrics(fn(halves[k]),halves[1-k]) for k in (0,1)]
        h={q:np.mean([x[q] for x in hs]) for q in hs[0]};ins=metrics(fn(allc),allc)
        print(f" {name:22s} HONEST top1 {h['top1']:.4f} sinkhorn {h['sk']:.4f} util {h['util']:.2f} | in-sample top1 {ins['top1']:.4f} sinkhorn {ins['sk']:.4f} (T {ins['T']}) util {ins['util']:.2f}",flush=True)
    # M0 plain Mahalanobis, no calibration
    Yw=Y@Sih;Mw=Mu@Sih
    run('plain Mahalanobis',lambda fit:(Yw@Mw.T-0.5*(Mw**2).sum(1)[None]))
    # M1 v40 full-rank calibrated
    Y0=Y@U0;M0=Mu@U0;vd=np.maximum(np.diag(U0.T@shrink(Vt,.3)@U0),1e-6)
    for kappa in (0.5,1.0):
        def f(fit,kappa=kappa):
            a,b,H=calib(Y0,M0,fit,ev0/4);return ll_diag(Y0,M0,a,b,vd/4+kappa*H)
        run(f'v40 full-rank k={kappa}',f)
    # M2 fisher
    for r in (10,20,40,60,80,120,160,240,320,p):
        Ur=vf[:,:r];Yf=Yw@Ur;Mf=Mw@Ur
        for kappa in ((0.5,1.0) if r in (60,p) else (0.5,)):
            def f(fit,kappa=kappa):
                a,b,H=calib(Yf,Mf,fit,1.0);return ll_diag(Yf,Mf,a,b,1+kappa*H)
            run(f'fisher r={r} k={kappa}',f)
