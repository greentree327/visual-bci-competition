"""Chain message passing for the presentation order. An edge a->b belongs to one round; in every recording the trial of b used by its incoming edge is also the trial used by its outgoing edge in that round.
chainbp(S, LL): S = log likelihood ratio of adjacency from pairs (N x N), LL = list of trial-level log LR (4N x 4N, balanced). Returns S + forward + backward messages on the candidate edges (other entries unchanged)."""
import numpy as np,torch,time
def chainbp(S,LL,N=2748,top=48,iters=6,damp=.5,verbose=True,cap=6.):
    t0=time.time(); pri=np.log(5/N); S=S.clone(); S.fill_diagonal_(-50); m=torch.zeros(N,N,dtype=torch.bool); m.scatter_(1,S.topk(top,1)[1],True); m.scatter_(0,S.topk(top,0)[1],True); a,b=torch.where(m); E=len(a); D=len(LL); s0=S[a,b]
    M=torch.ones(D,E,5,5); off=torch.arange(4)
    for d,l in enumerate(LL): M[d,:,:4,:4]=l[(4*a[:,None]+off)[:,:,None],(4*b[:,None]+off)[:,None,:]].float().clamp(max=12).exp()
    pair=M.mean((2,3))                                        # [D,E]
    # padded lists of incoming / outgoing edges per node
    def lists(x):
        o=torch.argsort(x,stable=True); c=torch.bincount(x,minlength=N); mx=c.max().item(); L=torch.full((N,mx),-1); st=torch.cumsum(c,0)-c; pos=torch.arange(E)-st[x[o]]; L[x[o],pos]=o; return L
    IN,OUT=lists(b),lists(a); af=torch.full((D,E,5),.2); ab=af.clone(); mf=torch.zeros(E); mb=torch.zeros(E)   # af: forward distribution of the trial of b (head); ab: backward distribution of the trial of a (tail)
    def prob(x):   # edge probabilities with at most 5 in and 5 out
        p=torch.sigmoid(x+pri); 
        for _ in range(3): p=p/(torch.zeros(N).index_add_(0,a,p)/5).clamp(min=1)[a]; p=p/(torch.zeros(N).index_add_(0,b,p)/5).clamp(min=1)[b]
        return p
    def sweep(fwd):
        nb=IN if fwd else OUT; node=a if fwd else b; msg=af if fwd else ab; p=prob(s0+(mf if fwd else mb)); new=torch.empty(E); dist=torch.empty(D,E,5)
        T=M if fwd else M.transpose(2,3)                      # [D,E,5(shared node trial),5(other end)]
        for i in range(0,E,20000):
            e=torch.arange(i,min(i+20000,E)); z=nb[node[e]]; ok=z>=0; zz=z.clamp(min=0); back=(a[zz]==b[e][:,None]) if fwd else (b[zz]==a[e][:,None]); w=(p[zz]*ok*(~back))/5   # probability that z is the edge of the same round
            out=T[:,e].mean(3)                                 # evidence of e per trial of the shared node [D,e,5]
            lr=torch.zeros(len(e),z.shape[1]); 
            for d in range(D): lr+=torch.log((msg[d][zz]*out[d][:,None,:]).sum(2).clamp(min=1e-9))-torch.log(pair[d,e])[:,None]
            r=w*lr.clamp(max=40).exp(); r0=(1-w.sum(1)).clamp(min=.02); tot=r0+r.sum(1); new[e]=tot.log().clamp(-cap,3*cap)
            for d in range(D):
                be=(r[:,:,None]*msg[d][zz]).sum(1)+r0[:,None]*.2; be=be/be.sum(1,keepdim=True); q=(be[:,:,None]*T[d,e]).sum(1); dist[d,e]=q/q.sum(1,keepdim=True)
        return new,dist
    for it in range(iters):
        nf,df=sweep(True); nb_,db=sweep(False); g=0. if it==0 else damp; mf=g*mf+(1-g)*nf; mb=g*mb+(1-g)*nb_; af=g*af+(1-g)*df; ab=g*ab+(1-g)*db
        if verbose: P=torch.sigmoid(s0+mf+mb+pri); q=prob(s0+mf+mb); print('   BP',it+1,'links >.5/.9/.99/.999',[(P>t).sum().item() for t in(.5,.9,.99,.999)],'sum p^2 %.0f'%(q*q).sum().item(),f'{E} edges {time.time()-t0:.0f}s',flush=True)
    R=S.clone(); R[a,b]=s0+mf+mb; return R
