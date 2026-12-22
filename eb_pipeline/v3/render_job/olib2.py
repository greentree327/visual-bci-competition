# registration-aware expected-OCF optimiser. Fast float32/conv re-implementation of the official scorer's
# registration (rigid + bounded smooth flow) and of the matched-energy term (scales 1,2; stride-2 pooled grid).
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import sys, numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,'/home/user/visual-bci-competition/baseline')
from src.ocf import ocf_cuda as oc
from src.ocf.ocf_native import ANGLES, OFFSETS
def k1d(sigma,order=0):
    r=int(4*sigma+0.5); imp=np.zeros(2*r+1,np.float64); imp[r]=1
    return torch.tensor(gaussian_filter1d(imp,sigma,order=order,mode='constant')[::-1].copy(),dtype=torch.float32)
_M={}
def bmat(k,n,st):
    key=(id(k),n,st)
    if key not in _M:
        r=len(k)//2; m=torch.zeros((n+st-1)//st,n)
        for i in range(m.shape[0]):
            for j in range(max(0,i*st-r),min(n,i*st+r+1)): m[i,j]=k[j-i*st+r]
        _M[key]=m
    return _M[key]
def sep(x,ky,kx,st=1):
    """x (...,h,w): separable zero-padded filter, ky along rows, kx along columns (banded-matrix form; conv2d is slow here)"""
    return bmat(ky,x.shape[-2],st)@x@bmat(kx,x.shape[-1],st).T
G1=k1d(1); G2=k1d(2); G4=k1d(4)
def blur(x,g): return sep(x,g,g)
def unit_mass(x):
    s=blur(x,G2); return s/s.sum((-2,-1),keepdim=True).clamp_min(1e-12)
E=80
def _rot(t,angle):
    idx,valid=oc.rotation_index(E,angle,t.device); return (t.flatten(1)[:,idx]*valid).reshape_as(t)
@torch.no_grad()
def rigid(fixed,targets):
    """fixed (1 or K,80,80) unit-mass prediction; targets (K,80,80) padded binary -> rigid, translation, differ"""
    K=len(targets); best_err=torch.full((K,),float('inf')); best=torch.zeros((K,3),dtype=torch.long); rots=[]
    for ai,angle in enumerate(ANGLES):
        rt=targets if angle==0 else _rot(targets,angle); rots.append(rt)
        mv=F.pad(unit_mass(rt),(2,)*4)
        for dy,dx in OFFSETS:
            err=(fixed-mv[:,2-dy:2-dy+E,2-dx:2-dx+E]).abs().sum((-1,-2))
            imp=err<best_err-1e-10; best_err=torch.where(imp,err,best_err)
            best[imp,0]=ai; best[imp,1]=dy; best[imp,2]=dx
        if angle==0: simple=best.clone()
    opts=torch.stack(rots,1); b=torch.arange(K); gr=oc.grid(E,targets.device)
    rg=oc.nearest(opts[b,best[:,0]],gr-best[:,1:,None,None]); tr=oc.nearest(targets,gr-simple[:,1:,None,None])
    return rg,tr,(best!=simple).any(1)
@torch.no_grad()
def smooth(fixed,target,iters=60):
    gr=oc.grid(E,target.device); flow=torch.zeros((len(target),2,E,E)); mv=unit_mass(target)
    dy,dx=torch.gradient(mv,dim=(-2,-1)); f=torch.stack((mv,dy,dx),1)
    best_err=(fixed-mv).square().sum((-2,-1)); best_flow=flow; warped=f
    for _ in range(iters):
        grad=warped[:,1:]; res=fixed-warped[:,0]
        den=grad[:,0].square()+grad[:,1].square()+res.square()+1e-12
        delta=res[:,None]*grad/den[:,None]
        flow=oc.bound_field(blur(flow+0.8*blur(delta,G4),G1))
        warped=oc.bilinear(f,gr+flow)
        err=(fixed-warped[:,0]).square().sum((-2,-1)); imp=err<best_err
        best_err=torch.where(imp,err,best_err); best_flow=torch.where(imp[:,None,None,None],flow,best_flow)
    return oc.nearest(target,gr+best_flow)
@torch.no_grad()
def register(img,targets,iters=60):
    """img (64,64) tensor; targets (K,64,64) binary float tensor -> aligned targets (K,80,80)"""
    fixed=unit_mass(F.pad(img[None],(8,)*4)); t=F.pad(targets,(8,)*4)
    rg,tr,dif=rigid(fixed,t); fit=smooth(fixed,rg,iters); sel=torch.where(dif)[0]
    if len(sel):
        alt=smooth(fixed,tr[sel],iters)
        e0=(fixed-unit_mass(fit[sel])).square().sum((-2,-1)); e1=(fixed-unit_mass(alt)).square().sum((-2,-1))
        ch=e1<e0-1e-12; fit[sel]=torch.where(ch[:,None,None],alt,fit[sel])
    return fit
# ---- matched energy (scales 1,2) on aligned 80x80 targets, extra pad 8 -> 96
XP=8; H=E+2*XP; SC=(1,2); KS={s:(k1d(s,0),k1d(s,1),k1d(s,2)) for s in SC}
def dfields(x,sc=SC):
    """x (N,96,96) -> (N,S,4,H,H)"""
    out=[]
    for s in sc:
        g0,g1,g2=KS[s]
        gxx=sep(x,g0,g2); gyy=sep(x,g2,g0); gxy=sep(x,g1,g1); h=0.5*(gxx+gyy)
        out.append(torch.stack([gxx,h+gxy,gyy,h-gxy],1))
    return torch.stack(out,1)
def energy(D,st): return sep((D*D).sum(2),G2,G2,st).clamp_min(0)
SHIFTS=[(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)]
class Aligned:
    def __init__(self,fit,st=2,sc=SC):
        with torch.no_grad():
            self.st=st; self.sc=sc; D=dfields(F.pad(fit,(XP,)*4),sc); self.K=len(fit)
            self.E=energy(D,st); Ew=F.pad(energy(D,1),(1,)*4); self.Dw=F.pad(D,(1,)*4)
            self.Esh=torch.stack([Ew[...,1-dy:1-dy+H,1-dx:1-dx+H][...,::st,::st] for dy,dx in SHIFTS],1)
            self.Etot=self.E.sum((1,2,3))
def mscore(img,al):
    """img (64,64) in [0,1] (differentiable) vs aligned targets -> (K,)"""
    st=al.st; Dp=dfields(F.pad(img[None],(8+XP,)*4),al.sc); Ep=energy(Dp,st)[0]; k=al.K
    cr=torch.stack([(Dp*al.Dw[...,1-dy:1-dy+H,1-dx:1-dx+H]).sum(2) for dy,dx in SHIFTS],1)   # (K,9,S,H,H)
    cross=sep(cr,G2,G2,st).clamp_min(0); dn=Ep*al.Esh
    c2=(cross*cross/dn.clamp_min(1e-30)).clamp_max(1)*(dn>0)
    agree=c2.max(1)[0]; sh=(torch.minimum(Ep,al.E)*agree).sum((1,2,3)); tot=Ep.sum()+al.Etot-sh
    return 100*sh/tot
@torch.no_grad()
def fscore(img,targets,iters=60):
    """fast approximation of official OCF(img, each target) incl. registration -> numpy (K,)"""
    img=torch.as_tensor(img,dtype=torch.float32); targets=torch.as_tensor(targets,dtype=torch.float32)
    s=mscore(img,Aligned(register(img,targets,iters),st=1)).numpy().astype(np.float64)
    eq=(targets==img[None]).flatten(1).all(1).numpy(); s[eq]=100.0
    return s
def finish(img,power=1.0):
    return np.round(np.clip(img,0,1)**power*255).astype(np.uint8)
def optimise(targets,w,init,rounds=4,steps=9,lr=0.35,reg_iters=30,sc=(1,),ret_hist=False):
    """alternate: register the K targets to the current image, then Adam steps on sum_k w_k score(img, aligned_k)."""
    targets=torch.as_tensor(targets,dtype=torch.float32); w=torch.as_tensor(w,dtype=torch.float32)
    x0=np.clip(init,0.03,0.97); logit=torch.tensor(np.log(x0/(1-x0)),dtype=torch.float32,requires_grad=True)
    opt=torch.optim.Adam([logit],lr=lr); hist=[]
    for r in range(rounds):
        al=Aligned(register(torch.sigmoid(logit).detach(),targets,reg_iters),2,sc)
        for s in range(steps):
            e=(mscore(torch.sigmoid(logit),al)*w).sum(); opt.zero_grad(); (-e).backward(); opt.step(); hist.append(e.item())
    out=torch.sigmoid(logit).detach().numpy()
    return (out,hist) if ret_hist else out
