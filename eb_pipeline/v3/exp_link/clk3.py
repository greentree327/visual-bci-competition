# slow state shared by directly consecutive trials? residuals (character mean of the other repeats removed) of pairs (i,j) weighted by link posterior. Order from the OTHER seven recordings plus this one's own link evidence.
# Test = whitened similarity e_i' W e_j on real links against scrambled links, by window; then a slow axis learned on half of the characters and tested on the other half.
import sys,time,numpy as np,torch; from data import *; torch.set_num_threads(4); torch.set_flush_denormal(True); N=2748; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N); T=lambda q:torch.tensor(np.asarray(q,np.float32))
blk=lambda l:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,687)])
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=1)
A={k:torch.log(.36+.04*blk(torch.tensor(np.load(f'LRn_{k[0]}_{k[1]}.npy')))) for k in K}; S=sum(A.values()); rng=np.random.default_rng(0); half=torch.tensor(rng.permutation(N)<N//2); tot={}


# information (nats per true link) that activity after 40 ms adds to the link score. s = projection score; false pairs: mean and sd by link-score bin from the control; true pairs: shifted by d (and scale) fitted on half A of characters, tested on half B.
W0=((40,110),(110,180),(180,250)); res={}
import collections; G_=collections.defaultdict(list); D={}
for k in K:
    l=torch.tensor(np.load(f'LRn_{k[0]}_{k[1]}.npy')).float(); p=norm(torch.sigmoid(S-A[k]+pri)); i,j=torch.where(l>1.); L=l[i,j]; q=p[i//4,j//4]; b=blk(l)[i//4,j//4]; del l; pi=(q*.04*L.exp()/(.36+.04*b)).clamp(max=.97); g=torch.Generator().manual_seed(1); no=torch.where(q<.002)[0]; no=no[torch.randperm(len(no),generator=g)[:150000]]; yes=torch.where(pi>.03)[0]
    c=cum(load(*k)[0]); U=UN[k[0]]; E=[]
    for a,z in((0,40),)+W0+((40,250),(150,250)):
        x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(4*N,U)); E.append((e-e.mean(0))/e.std(0))
    f=E[4]; # remove what the first 40 ms of the same trial already tell (they were used by the link score)
    B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f); fr=f-E[0]@B; fr=fr/fr.std(0); D[k]=(i,j,L,pi,no,yes,E,fr); print(k,'candidate pairs',len(yes),'expected true %.0f'%pi[yes].sum(),f'',flush=True)
def scores(k):
    i,j,L,pi,no,yes,E,fr=D[k]; f=E[4]; U=f.shape[1]; n=len(f); cv=f.T@f/n; I_=torch.eye(U); iC=torch.linalg.inv(.8*cv+.2*I_); Cw=(E[1].T@E[3]+E[3].T@E[1])/2/n; ev,V=torch.linalg.eigh(Cw); lowr=lambda r:(V[:,-r:]*ev[-r:])@V[:,-r:].T; o={'all units, whitened':(f@iC,f),'all units, after removing 0-40':(f@iC,fr)}
    for r in(1,3,8,20): M=iC@lowr(r)@iC; o[f'persistent axes, rank {r}']=(f@M,fr)
    o['persistent axes, full']=(f@(iC@(V*ev.clamp(min=0))@V.T@iC),fr); o['late of i, persistent full']=(E[5]@(iC@(V*ev.clamp(min=0))@V.T@iC),fr); o['per unit only']=(f,fr); o['population rate']=(f.mean(1,keepdim=True),fr.mean(1,keepdim=True)); return o
bins=torch.tensor([1.,2,3,4,5,6,7,20]); half=torch.tensor(np.random.default_rng(3).permutation(N)<N//2)
for mm in('mice1','mice2'):
    acc=collections.defaultdict(lambda:[[],[],[]])
    for k in K:
        if k[0]!=mm: continue
        i,j,L,pi,no,yes,E,fr=D[k]
        for nm,(a,b) in scores(k).items():
            sc=lambda q:(a[i[q]]*b[j[q]]).sum(1); s0,s1=sc(no),sc(yes); b0,b1=torch.bucketize(L[no],bins),torch.bucketize(L[yes],bins); m0=torch.zeros(len(yes)); sd=torch.ones(len(yes))
            for t in range(1,8):
                u=b0==t
                if u.sum()>30: m0[b1==t]=s0[u].mean(); sd[b1==t]=s0[u].std()
                elif (b1==t).any(): u=b0>=t-2; m0[b1==t]=s0[u].mean(); sd[b1==t]=s0[u].std()
            acc[nm][0].append((s1-m0)/sd); acc[nm][1].append(pi[yes]); acc[nm][2].append(half[i[yes]//4])
    for nm,(a,b,h) in acc.items():
        y,pp,h=torch.cat(a),torch.cat(b),torch.cat(h); ds=torch.linspace(0,2,81); 
        def ll(d,v,m): return torch.log(1-pp[m]+pp[m]*torch.exp(-.5*((y[m]-d)/v)**2+.5*y[m]**2-np.log(v)).clamp(max=1e6)).sum().item()
        g=0;dd=[]
        for tr in(h,~h): best=max(((ll(d,v,tr),d.item(),v) for d in ds for v in(1.,1.1,1.2,1.35,1.5)),key=lambda t:t[0]); g+=ll(best[1],best[2],~tr); dd.append(best[1:])
        print(mm,f'{nm:34s} shift {dd[0][0]:.2f}/{dd[1][0]:.2f} sd {dd[0][1]}/{dd[1][1]} | held-out gain {g:+.1f} total = {g/pp.sum().item():+.3f} nats per true link ({pp.sum():.0f} expected)',flush=True)
