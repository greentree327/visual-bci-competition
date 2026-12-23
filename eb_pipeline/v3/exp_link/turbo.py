"""Joint inference of adjacency (character a directly before b in some round) from trial-link log ratios of several recordings. Each trial has at most one predecessor/successor (balanced assignment with 20% unseen).
turbo(files, iters, scramble) -> S (n x n log likelihood ratio of adjacency), per-recording extrinsic terms"""
import numpy as np,torch,time; N=2748; n=4*N
def turbo(LRs,iters=8,scr=None,damp=.5,hold=None,log=True,truth=None,A0=None):
    A=[torch.zeros(N,N) for _ in LRs] if A0 is None else [a.clone() for a in A0]; pri=np.log(5/N); t0=time.time()
    for it in range(iters):
        S=sum(A)
        for d,LR in enumerate(LRs):
            C=S-A[d]; p=torch.sigmoid(C+pri); p.fill_diagonal_(0)
            for _ in range(5): p=(p*(5/p.sum(1,keepdim=True))).clamp(max=1); p=(p*(5/p.sum(0,keepdim=True))).clamp(max=1)
            if scr is not None: q=scr[d]; p_=p[q][:,q]
            else: p_=p
            W=p_*.04; u=torch.ones(n); v=torch.ones(n); B=916; lr=LR
            get=lambda i:lr[4*i:4*(i+B)].float().clamp(max=9).exp()*W[i:i+B].repeat_interleave(4,0).repeat_interleave(4,1)
            K=torch.cat([get(i) for i in range(0,N,B)])
            for _ in range(6): u=1/(K@v+.2); v=1/(K.T@u+.2)
            E=torch.empty(N,N)
            for i in range(0,N,B):
                P=u[4*i:4*(i+B),None]*K[4*i:4*(i+B)]*v; P.div_((1-P).clamp(min=1e-3)); E[i:i+B]=P.view(-1,4,N,4).sum((1,3))/W[i:i+B].clamp(min=1e-12)
            del K
            a=torch.log(.36+.04*E); a.fill_diagonal_(0)
            if scr is not None: iq=torch.argsort(scr[d]); a=a[iq][:,iq]
            S=S-A[d]; A[d]=damp*A[d]+(1-damp)*a if it else a; S=S+A[d]
        if log:
            P=torch.sigmoid(S+pri); P.fill_diagonal_(0); c=P>.9; print('it',it,'links >.5/.9/.99/.999',[(P>t).sum().item() for t in(.5,.9,.99,.999)],'max succ/pred per char',c.sum(1).max().item(),c.sum(0).max().item(),f'{time.time()-t0:.0f}s',flush=True)
    return S,A
if __name__=='__main__':
    import sys; torch.set_num_threads(4); K_=[(m,s) for m in('mice1','mice2') for s in(1,2,3,4)]; L=[torch.tensor(np.load(f'LR_{m}_{s}.npy')) for m,s in K_]; g=torch.Generator().manual_seed(0)
    print('SCRAMBLED CONTROL'); turbo(L,4,scr=[torch.randperm(N,generator=g) for _ in L]); print('REAL'); S,A=turbo(L,int(sys.argv[1])); np.save('S_turbo.npy',S.numpy()); np.save('A_turbo.npy',torch.stack(A).numpy().astype(np.float16))
