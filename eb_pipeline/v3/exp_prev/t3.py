# decode the PREVIOUS character of training trials from 0-40 ms, pooled over sessions; validation = agreement of the two mice (no labels of the order exist)
import sys,numpy as np,torch; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
torch.set_num_threads(4); N=2748; rng=np.random.default_rng(0); Ev={}
def logadd(x): return torch.logsumexp(x,1)
for m in MICE:
    X=raw_train(m); f=lambda a,b:np.stack([np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375) for x in X]); e=f(0,8); l=f(42,50); e-=e.mean((1,2),keepdims=True); l-=l.mean((1,2),keepdims=True)
    M=l.mean(2); nv=l.var(2,ddof=1).mean((0,1)); sg=np.maximum(np.mean([(M[i]*M[j]).mean(0) for i in range(4) for j in range(i)],0),1e-5); T=l.mean((0,2)); T=T*sg/(sg+nv/16); T-=T.mean(0)
    S=np.mean([np.cov(e[s].reshape(-1,MICE[m]).T) for s in range(4)],0); S=.9*S+.1*np.diag(np.diag(S)); W=np.linalg.inv(S); TT=torch.tensor(T,dtype=torch.float32); A=torch.tensor(T@W,dtype=torch.float32); h=.5*(A*TT).sum(1); et=torch.tensor(e)
    for nm in ('real','null'):
        E=torch.zeros(N,N)
        for s in range(4):
            x=et[s] if nm=='real' else et[s][torch.tensor(rng.permutation(N))]           # null: groups of different characters
            L=torch.einsum('nru,pu->nrp',x,A)-h; E+=torch.log(.2+.2*torch.exp(L).sum(1))   # one of 5 rounds has predecessor p; it is a training trial 4 times in 5
        Ev[m,nm]=E
        mx=E.max(1).values; print(m,nm,'evidence max: mean %.2f 90%% %.2f 99%% %.2f'%(mx.mean(),mx.quantile(.9),mx.quantile(.99)),flush=True)
def rk(a,b,k=5):      # rank under b of the k best predecessors under a
    i=a.topk(k,1).indices; v=b.gather(1,i); return torch.stack([(b>v[:,j:j+1]).sum(1) for j in range(k)],1).float()
for nm in ('real','null'):
    r=rk(Ev['mice1',nm],Ev['mice2',nm]); print(nm,'rank in mouse 2 of mouse 1 top-5 predecessors: median %.0f (chance 1374)'%r.median(),'| in top 10: %.4f (chance %.4f)'%((r<10).float().mean(),10/N))
E_=Ev['mice1','real']+Ev['mice2','real']; mx=E_.max(1).values; e0=(Ev['mice1','null']+Ev['mice2','null']).max(1).values; print('both mice: max evidence real %.2f null %.2f'%(mx.mean(),e0.mean()),'| rows above the null 99%% point: %.3f'%(mx>e0.quantile(.99)).float().mean())
torch.save({k:v.half() for k,v in Ev.items() if k[1]=='real'},'Ev.pt')
