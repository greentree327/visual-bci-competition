# slow state shared by directly consecutive trials? residuals (character mean of the other repeats removed) of pairs (i,j) weighted by link posterior. Order from the OTHER seven recordings plus this one's own link evidence.
# Test = whitened similarity e_i' W e_j on real links against scrambled links, by window; then a slow axis learned on half of the characters and tested on the other half.
import sys,time,numpy as np,torch; from data import *; torch.set_num_threads(4); torch.set_flush_denormal(True); N=2748; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N); T=lambda q:torch.tensor(np.asarray(q,np.float32))
blk=lambda l:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,687)])
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=1)
A={k:torch.log(.36+.04*blk(torch.tensor(np.load(f'LRn_{k[0]}_{k[1]}.npy')))) for k in K}; S=sum(A.values()); rng=np.random.default_rng(0); half=torch.tensor(rng.permutation(N)<N//2); tot={}
for k in K:
    l=torch.tensor(np.load(f'LRn_{k[0]}_{k[1]}.npy')).float().exp()*.04; p=norm(torch.sigmoid(S-A[k]+pri)); I=[];J=[];W=[]
    for a in range(0,N,229):
        r=l[4*a:4*(a+229)].view(-1,4,N,4); q=p[a:a+229][:,None,:,None]; z=q*r/(.36+r.sum((1,3),keepdim=True)); i,b,c,j=torch.where(z>.15); I.append(4*(i+a)+b);J.append(4*c+j);W.append(z[i,b,c,j])
    I,J,W=torch.cat(I),torch.cat(J),torch.cat(W); del l; c=cum(load(*k)[0]); U=UN[k[0]]; out=[]
    for a,b in((0,40),(40,250),(60,150),(150,250)):
        x=np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(4*N,U)); e=(e-e.mean(0))/e.std(0); cv=e.T@e/len(e); iC=torch.linalg.inv(.8*cv+.2*torch.eye(U)); ei,ej=e[I],e[J]; s=((ei@iC)*ej).sum(1); perm=torch.randperm(len(J)); s0=((ei@iC)*ej[perm]).sum(1); raw=(ei*ej).mean(1)
        out.append(f'{a}-{b}: per-unit corr {(W*raw).sum()/W.sum():+.4f}, whitened {(W*s).sum()/W.sum():+.3f} +- {(W*W*s*s).sum()**.5/W.sum():.3f}, scrambled {(W*s0).sum()/W.sum():+.3f}')
        if (a,b)==(40,250):
            h=half[I//4]&half[J//4]; g=~half[I//4]&~half[J//4]; C=(ei[h]*W[h][:,None]).T@ej[h]/W[h].sum(); C=(C+C.T)/2; Li=torch.linalg.cholesky(iC); M=Li.T@C@Li; ev,V=torch.linalg.eigh(M); ax=Li@V[:,-3:]; ax=ax/(e@ax).std(0); u=(e@ax); r=[(W[g]*u[I[g],d]*u[J[g],d]).sum().item()/W[g].sum().item() for d in(2,1,0)]; out.append(f'   learned axes, held-out pairs: correlation {r[0]:+.3f} {r[1]:+.3f} {r[2]:+.3f} (+- {(1/(W[g].sum()**2/(W[g]**2).sum()))**.5:.3f})')
    print(k,f'{len(I)} pairs, expected true {W.sum():.0f}\n   '+'\n   '.join(out),flush=True)
