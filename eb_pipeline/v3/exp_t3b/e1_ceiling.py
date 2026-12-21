# ceiling simulation: how much would perfect templates give? (model-based)
import sys,time; sys.path.insert(0,'/home/user/work/exp_t3'); from a5 import *
torch.manual_seed(0)
for m,s in (('mice1',3),('mice2',3)):
    fe,nb='a5',5; Z=getZ(m,fe); rep=3
    trials=[Z[k] for k in range(4)]; trials[s]=np.delete(Z[s],rep,1)
    t=time.time(); LL,o=t3_ll_z(trials,s,Z[s][:,rep],cv,dict(nb=nb),nb=nb,ret_all=True); print('real',m,s,fmt(metrics(LL,hung=False,sink=False)),time.time()-t,flush=True)
    T=o['T']; D=T.shape[1]; S=ncov([T64(trials[s])]);
    Ls=torch.linalg.cholesky(S+1e-6*torch.eye(D,dtype=torch.float64))
    x=T+torch.randn(2748,D,dtype=torch.float64)@Ls.T
    for g in (0.,0.5):
        Sn=(1-g)*S+g*torch.diag(torch.diag(S)); Lam=torch.linalg.inv(Sn+0.01*torch.diag(torch.diag(S))); TL=T@Lam
        print(' sim perfect templates g',g,fmt(metrics(((x@TL.T)-0.5*(TL*T).sum(1)[None]).numpy(),hung=False,sink=False)),flush=True)
    # noisy templates: per-dim error with variance = Vp diag implied (use Lam^-1 - Sn - ridge)
    Lam=o['Lam']; Vtot=torch.linalg.inv(Lam); Sn=0.5*S+0.5*torch.diag(torch.diag(S)); Vp=Vtot-Sn-0.1*torch.diag(torch.diag(S))
    print(' trace S',float(torch.trace(S)),'trace Vp',float(torch.trace(Vp)),'signal var of T',float(T.var(0).sum()))
    Tn=T+torch.randn(2748,D,dtype=torch.float64)*torch.sqrt(torch.diag(Vp).clamp_min(0)); TL=Tn@Lam
    print(' sim noisy templates',fmt(metrics(((x@TL.T)-0.5*(TL*Tn).sum(1)[None]).numpy(),hung=False,sink=False)),flush=True)
    # real-noise version: x = T + (actual trial residual of another char) -> non-gaussian noise but perfect templates
    res=T64(Z[s][:,rep])-T64(Z[s]).mean(1); res=res*np.sqrt(4/3); perm=torch.randperm(2748); xr=T+res[perm]
    Lam2=torch.linalg.inv(Sn+0.01*torch.diag(torch.diag(S))); TL=T@Lam2
    print(' sim perfect templates, real residuals',fmt(metrics(((xr@TL.T)-0.5*(TL*T).sum(1)[None]).numpy(),hung=False,sink=False)),flush=True)
