import sys,time; sys.path.insert(0,'/home/user/work/exp_t3'); from a5 import *
torch.manual_seed(0)
for m,s in (('mice1',3),('mice2',3)):
    fe,nb='a5',5; Z=getZ(m,fe); rep=3
    trials=[Z[k] for k in range(4)]; trials[s]=np.delete(Z[s],rep,1)
    LL,o=t3_ll_z(trials,s,Z[s][:,rep],cv,dict(nb=nb),nb=nb,ret_all=True)
    T=o['T']; D=T.shape[1]; S=ncov([T64(trials[s])]); Sn=0.5*S+0.5*torch.diag(torch.diag(S))
    Vp=torch.linalg.inv(o['Lam'])-Sn-0.1*torch.diag(torch.diag(S)); vd=torch.diag(Vp).clamp_min(0)
    res=(T64(Z[s][:,rep])-T64(Z[s]).mean(1))*np.sqrt(4/3); xr=T+res[torch.randperm(2748)]
    e0=torch.randn(2748,D,dtype=torch.float64)
    for f in (1,.75,.5,.35,.25,.1,0):
        Tn=T+e0*torch.sqrt(vd*f); Lam=torch.linalg.inv(Sn+f*Vp+0.1*torch.diag(torch.diag(S))); TL=Tn@Lam
        print(m,'template err frac',f,fmt(metrics(((xr@TL.T)-0.5*(TL*Tn).sum(1)[None]).numpy(),hung=False,sink=True)),flush=True)
