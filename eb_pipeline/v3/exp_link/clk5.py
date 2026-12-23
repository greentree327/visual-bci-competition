"""Clock per trial. Start = lowest-F direction; then EM: each trial has a time t in [0,1] (25 bins, 5 rounds x 5), the 4 repeats of a character sit in 4 different rounds; activity = character mean + drift curve(t) + noise (full covariance).
clock(c) -> posterior over the 25 time bins for each trial (4N x 25)."""
import numpy as np,torch,itertools; from data import *; N=2748
PM=np.array(list(itertools.permutations(range(5),4)))   # 120 ways to put 4 repeats in 5 rounds
def clock(c,it=25,B=5,mode='real',seed=0,verbose=True,win=((0,125),(125,250)),smooth=2.):
    U=c.shape[1]; c=c[:4*N]; x=np.concatenate([np.sqrt(c[...,b]-c[...,a]+.375) for a,b in win],1).astype(np.float64); 
    if mode=='shuffled': x=x[np.random.default_rng(seed).permutation(4*N)]
    x=x.reshape(N,4,-1); x=(x-x.mean((0,1)))/(x.std((0,1))+1e-3); D=x.shape[2]; m=x.mean(1); Bc=4*np.cov(m.T); e=x-m[:,None]; W=np.einsum('nki,nkj->ij',e,e)/(3*N); L=np.linalg.inv(np.linalg.cholesky(.95*W+.05*np.eye(D))); ev,V=np.linalg.eigh(L@Bc@L.T); d=L.T@V[:,0]; z=e@d; z=z/z.std(); T_=5*B; tt=(np.arange(T_)+.5)/T_
    # initial time posterior from the 1-D projection; responsibilities over 120 arrangements
    lp=-.5*(z[...,None]-(tt-.5)*3)**2; mu=None
    for i in range(it):
        R=lp.reshape(N,4,5,B); rl=np.logaddexp.reduce(R,-1); a=sum(rl[:,k][:,PM[:,k]] for k in range(4)); ll=np.logaddexp.reduce(a,1); a=np.exp(a-ll[:,None]); q=np.zeros((N,4,5)); 
        for k in range(4):
            for r in range(5): q[:,k,r]=a[:,PM[:,k]==r].sum(1)
        g=(np.exp(R-rl[...,None])*q[...,None]).reshape(N,4,T_)          # posterior over time bins
        if i==it-1: break
        # M step: curve per bin on character-centred activity, corrected for centring by alternating the character mean
        for _ in range(2):
            fit=0 if mu is None else g@mu; ch=(x-fit).mean(1,keepdims=True); y=x-ch; w=g.sum((0,1)); mu=np.einsum('nkt,nkd->td',g,y)/w[:,None]; k_=np.exp(-.5*((tt[:,None]-tt)*T_/smooth)**2); mu=(k_*w)@mu/(k_*w).sum(1,keepdims=True); mu-=mu.mean(0)
        r_=y-g@mu; S=np.einsum('nki,nkj->ij',r_,r_)/(3*N); S=.9*S+.1*np.diag(np.diag(S)); iS=np.linalg.inv(S); ch=(x-g@mu).mean(1,keepdims=True); y=x-ch; h=mu@iS; lp=y@h.T-.5*(h*mu).sum(1)
        lp-=lp.max(-1,keepdims=True)
    info=(g*np.log(np.maximum(g,1e-12)*T_)).sum(-1).mean()
    if verbose: print(f'   {mode}: F {ev[0]:.3f} (in sample), curve size {np.sqrt((h*mu).sum(1).mean()):.2f}, information per trial {info:.3f} nats, round certainty {q.max(-1).mean():.3f}, mean likelihood {ll.mean():.3f}',flush=True)
    return g.reshape(4*N,T_)
if __name__=='__main__':
    for mm in('mice1','mice2'):
        for s in(1,2,3,4):
            c=cum(load(mm,s)[0]); print(mm,s); G=clock(c); clock(c,mode='shuffled'); np.save(f'clk_{mm}_{s}.npy',G.astype(np.float32))
