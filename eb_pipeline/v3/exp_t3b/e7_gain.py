# idea 2: does the per-trial population state modulate the signal gain? slope of held-out trial on its true template, by quintile of
# (a) population spike count of the trial, (b) projection on top noise eigenvector. Also top-1 within-fold when templates are scaled by a per-trial gain.
from lib import *
from e4_base import run
from e6_pois import raw
for m,s in BLOCKS:
    rep=3; fs='b5'; tp,x=run(m,s,rep,fs); x=T64(x); T=tp['T']; S=tp['Ss']; dS=torch.diag(torch.diag(S))
    Lam=torch.linalg.inv(0.5*S+0.5*dS+tp['Vp']+0.1*dS); TL=T@Lam
    num=(x*TL).sum(1); den=(T*TL).sum(1)                       # per-trial slope estimate = num/den (noisy), pooled by group
    pop=torch.as_tensor(raw(m)[s][:,rep,:,8:50].reshape(2748,-1).sum(1).astype(np.float64))
    ev,V=torch.linalg.eigh(S); p1=(x@V[:,-1]); p1=p1*torch.sign(torch.corrcoef(torch.stack([p1,pop]))[0,1])
    print(m,s+1,'overall slope %.3f'%(num.sum()/den.sum()),' corr(pop,pc1) %.2f'%torch.corrcoef(torch.stack([p1,pop]))[0,1])
    for nm,v in (('popcount',pop),('pc1',p1)):
        q=torch.quantile(v,torch.linspace(0,1,6,dtype=torch.float64)); sl=[]
        for i in range(5):
            ix=(v>=q[i])&(v<=q[i+1]); sl.append(float(num[ix].sum()/den[ix].sum()))
        print('   slope by quintile of',nm,np.round(sl,3))
    # gain-corrected decode: template scale g_t = 1 + k*(standardised pop), k fitted on TRAINING repeats (hold out each inner rep) -> here just scan k (optimistic upper bound)
    zp=(pop-pop.mean())/pop.std(); base=met_fold(x@TL.T-0.5*den[None])
    print('   base',fmt(base))
    for k in (0.1,0.2,0.3):
        g=(1+k*zp).clamp(0.3,2)[:,None]; LL=g*(x@TL.T)-0.5*g**2*den[None]; print('   k',k,fmt(met_fold(LL)))
