"""Simulated J from 7 recordings (4 known repeats each), true order planted, real clock posteriors. args: tag mu1 mu2 heldout_mouse"""
import sys; from jreal import *; from itertools import permutations
P5=np.array(list(permutations(range(5))))   # perm[r]=item in round r
def plant(seed):
    g=np.random.default_rng(seed); su=np.empty((5,N),int)
    for r in range(5): o=g.permutation(N); su[r][o]=np.roll(o,-1)
    return su
def slots(Q,g):   # Q (N,R items,5): sample true item->round assignment, items 0..3 known, 4 = the rest
    q=Q.view(N,4,5).numpy().astype(np.float64)+1e-9; w=np.ones((N,120))
    for r in range(5): it=P5[:,r]; w*=np.where(it<4,q[:,np.minimum(it,3),r],1.)
    c=np.cumsum(w,1); p=(c<g.random((N,1))*c[:,-1:]).sum(1); return P5[p]   # (N,5): item in round r
def gen(shape,mu,G): 
    x=torch.empty(shape)
    for i in range(0,shape[0],1024): x[i:i+1024].normal_(-mu,(2*mu)**.5,generator=G)
    return x
if __name__=='__main__':
    tag,m1,m2,ho=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),(sys.argv[4],4); su=plant(1); J=torch.zeros(5,N,N,dtype=torch.float16); ix=torch.arange(n4)
    for q_,k in enumerate(SG):
        if k==ho: continue
        g=np.random.default_rng(100+q_); G=torch.Generator().manual_seed(100+q_); mu=m1 if k[0]=='mice1' else m2; Q=ckq(k); tr=slots(Q,g); l=gen((n4,n4),mu,G)
        for r in range(5):
            i,j=tr[:,r],tr[su[r],r]; ok=(i<4)&(j<4); a=np.arange(N)[ok]; l[4*a+i[ok],4*su[r][ok]+j[ok]]=torch.tensor(g.normal(mu,(2*mu)**.5,ok.sum()).astype(np.float32))
        l.clamp_(max=12.).exp_(); l.view(N,4,N,4)[I_,:,I_,:]=0; m=Q.view(N,4,5).sum(1).clamp(max=1); W0=Q.sum(0); u,v=torch.ones(n4,5),torch.ones(n4,5)
        for r in range(5):
            w=Q[:,r]; o=torch.cat([((l[4*a:4*a+1024]*w[4*a:4*a+1024,None])*w).view(-1,4,N,4).sum((1,3)) for a in range(0,N,256)]); J[r]+=torch.log((1-m[:,r][:,None]*m[:,r]).clamp(min=0)+o+1e-3).half()
        del l
    J[:,I_,I_]=-9; np.save(f'/dev/shm/f_S_{tag}.npy',J.numpy()); j=J.float(); S=torch.logsumexp(j,0)-np.log(5); p=torch.sigmoid(S+np.log(5/N)); p.fill_diagonal_(0)
    for _ in range(8): p*=5/p.sum(1,keepdim=True); p*=5/p.sum(0,keepdim=True)
    p.clamp_(max=1); R=p*torch.softmax(j,0); a=np.arange(N); print(sys.argv[1:],'sum p2 %.0f per round %.0f'%((p*p).sum(),(R*R).sum()),[(p>x).sum().item() for x in(.5,.9)],'true mass %.4f right round %.4f'%(np.mean([p[a,su[r]].mean() for r in range(5)]),np.mean([R[r][a,su[r]].mean() for r in range(5)])),f'{time.time()-t0:.0f}s',flush=True)
