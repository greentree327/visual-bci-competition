"""Task-2 read-out in simulation. args: mouse J-tag add mu seed passes  -> saves evidence (N groups, N characters): current formula and joint formula"""
import sys; mm,tag,add,mu,seed,IT=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]); CKK=len(sys.argv)>7
import numpy as np,torch; from bpr import *; import simj; t0=time.time(); n4=4*N; g=np.random.default_rng(2000+seed); GG=torch.Generator().manual_seed(seed+17); su=simj.plant(1); W2={'mice1':(.438,.133,.365),'mice2':(.487,.193,.244)}[mm]; V=np.load(f'/dev/shm/f_V2_{mm}.npy'); C0=sum(w*torch.tensor(v).float() for w,v in zip(W2,V)); C0=C0-C0.max(1,keepdim=True)[0]; del V
J=torch.tensor(np.load(f'/dev/shm/f_S_{tag}.npy'))
if add>0:
    for r in range(5): x=torch.empty(N,N).normal_(-add,(2*add)**.5,generator=GG); x[I_,torch.tensor(su[r])]+=2*add; J[r]=(J[r].float()+x).clamp(-60,60).half()
J[:,I_,I_]=-9; j=J.float(); del J; ls=torch.logsumexp(j,0); p=torch.sigmoid(ls-np.log(5)+np.log(5/N)); p.fill_diagonal_(0); p=norm5(p)
for r in range(5): j[r]=p*(j[r]-ls).exp()
a_=np.arange(N); print('   order (7 other recordings): sum p2/5N %.3f, mass on true links %.3f, right round %.3f'%((p*p).sum()/5/N,np.mean([p[a_,su[r]].mean() for r in range(5)]),np.mean([j[r][a_,su[r]].mean() for r in range(5)])),flush=True); Rr=j.half(); del j,p,ls
Q=simj.ckq((mm,4)); tr=simj.slots(Q,g); 
if CKK: Q=torch.full_like(Q,.2)
L=torch.empty(n4,n4,dtype=torch.float16)
for i in range(0,n4,1024): L[i:i+1024]=simj.gen((min(1024,n4-i),n4),mu,GG).half()
for r in range(5):
    i,b=tr[:,r],su[r]; k=tr[b,r]; o=(i<4)&(k<4); L[4*a_[o]+i[o],4*b[o]+k[o]]=torch.tensor(g.normal(mu,(2*mu)**.5,o.sum()).astype(np.float32)).half()
for i in range(0,n4,1024): L[i:i+1024]=L[i:i+1024].float().clamp(max=11).exp().half()
L.view(N,4,N,4)[I_,:,I_,:]=0
def post(C): E=expn(C); m,nu=match(E,40); t=(E*m*nu).clamp(max=1e9); return t/(1+t)
def msgs(q):   # M[d][r] (4N,N): evidence that trial (u,j) sits in round r as character a, from its predecessor (0) / successor (1)
    for d in(0,1):
        for r in range(5):
            w=Q[:,r]*5; R_=Rr[r].float() if d==0 else Rr[r].float().T; H=q@R_   # H[u',a]: probability that group u' is the neighbour of character a in round r
            o=torch.zeros(n4,N)
            for i in range(0,n4,1024):
                X=(L[:,i:i+1024].T if d==0 else L[i:i+1024]).float()*w; o[i:i+1024]=X.view(len(X),N,4).sum(2)@H/5
            o+=.2*H.sum(0) ; yield d,r,o
def both(q):
    A=[torch.zeros(n4,N),torch.zeros(n4,N)]; P=[None]*5
    for d,r,o in msgs(q): A[d]+=Q[:,r][:,None]*o; P[r]=o.clamp(1e-4,200).half() if d==0 else (P[r].float()*o.clamp(1e-4,200)).half()
    cur=[torch.log(x+1e-3).view(N,4,N).sum(1) for x in A]; del A; S=torch.empty(N,N)
    for u in range(0,N,128):
        e=min(u+128,N); f=torch.ones(5,5,e-u,N)
        for r in range(5): f[:4,r]=(P[r][4*u:4*e].float()*Q[4*u:4*e,r][:,None]*5).view(e-u,4,N).permute(1,0,2)
        # permanent over rounds by dynamic programming on subsets of items
        dp={0:torch.ones(e-u,N)}
        for r in range(5):
            nd={}
            for s_,v in dp.items():
                for t in range(5):
                    if not s_>>t&1: k=s_|1<<t; y=v*f[t,r]; nd[k]=nd[k]+y if k in nd else y
            dp=nd
        S[u:e]=torch.log(dp[31]/120+1e-12)
    return cur[0],cur[1],S
TG=f'{mm}_{tag}_{add:g}_{mu:g}'+('_nock' if CKK else ''); q1=q2=post(C0); print('visual: posterior at truth %.3f max %.3f'%(q1[I_,I_].mean(),q1.max(1)[0].mean()),flush=True)
for it in range(1,IT+1):
    a,b,s=both(q1)
    if it>1: s=both(q2)[2]
    np.save(f'/dev/shm/f_s2_{TG}_{it}.npy',torch.stack([a,b,s]).numpy()); q1=post(C0+c0(a)+c0(b)) if 0 else post(C0+a-a.max(1,keepdim=True)[0]+b-b.max(1,keepdim=True)[0]); q2=post(C0+s); import resource; print(TG,'pass',it,'posterior at truth/max: current formula %.3f/%.3f, joint %.3f/%.3f'%(q1[I_,I_].mean(),q1.max(1)[0].mean(),q2[I_,I_].mean(),q2.max(1)[0].mean()),'peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),f'{time.time()-t0:.0f}s',flush=True)
