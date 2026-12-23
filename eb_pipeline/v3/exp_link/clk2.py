# slow state shared by directly consecutive trials? residuals (character mean of the other repeats removed) of pairs (i,j) weighted by link posterior. Order from the OTHER seven recordings plus this one's own link evidence.
# Test = whitened similarity e_i' W e_j on real links against scrambled links, by window; then a slow axis learned on half of the characters and tested on the other half.
import sys,time,numpy as np,torch; from data import *; torch.set_num_threads(4); torch.set_flush_denormal(True); N=2748; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N); T=lambda q:torch.tensor(np.asarray(q,np.float32))
blk=lambda l:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,687)])
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=1)
A={k:torch.log(.36+.04*blk(torch.tensor(np.load(f'LRn_{k[0]}_{k[1]}.npy')))) for k in K}; S=sum(A.values()); rng=np.random.default_rng(0); half=torch.tensor(rng.permutation(N)<N//2); tot={}

# matched control: pairs with the same link score, supported (p>.3) or not supported (p<.002) by the order from the other seven recordings
P_={}
for k in K:
    l=torch.tensor(np.load(f'LRn_{k[0]}_{k[1]}.npy')).float(); p=norm(torch.sigmoid(S-A[k]+pri)); i,j=torch.where(l>2.); L=l[i,j]; q=p[i//4,j//4]; del l; g=torch.Generator().manual_seed(0); sup=q>.3; no=torch.where(q<.002)[0]; edges=[2,3,4,5,6,7,12.1]; c=cum(load(*k)[0]); U=UN[k[0]]; print(k,'supported pairs',sup.sum().item(),flush=True)
    for a,b in((0,40),(40,250),(80,250)):
        x=np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(4*N,U)); e=(e-e.mean(0))/e.std(0); iC=torch.linalg.inv(.8*(e.T@e/len(e))+.2*torch.eye(U)); f=lambda z:(((e[i[z]]@iC)*e[j[z]]).sum(1)); d=[];se=[];nn=[];lab=''; ptrue=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            u=torch.where(sup&(L>=lo)&(L<hi))[0]; v=no[(L[no]>=lo)&(L[no]<hi)]; v=v[torch.randperm(len(v),generator=g)[:20000]]
            if len(u)<15 or len(v)<15: continue
            y,w=f(u),f(v); d.append((y.mean()-w.mean()).item()); se.append((y.var()/len(y)+w.var()/len(w)).item()**.5); nn.append(len(u)); lab+=f' [{lo}-{hi:.0f}: n {len(u)}, {y.mean():+.2f} vs {w.mean():+.2f}]'
        d,se=np.array(d),np.array(se); w=1/se**2; print(f'   {a}-{b}: supported minus control {(d*w).sum()/w.sum():+.3f} +- {w.sum()**-.5:.3f} |'+lab,flush=True)
