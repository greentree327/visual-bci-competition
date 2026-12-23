import numpy as np,torch; N=2748; torch.set_num_threads(4); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N)
blk=lambda l:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,687)])
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=1)
A={k:torch.log(.36+.04*blk(torch.tensor(np.load(f'LRn_{k[0]}_{k[1]}.npy')))) for k in K}; S=sum(A.values()); np.save('S8net.npy',S.numpy())
old=torch.tensor(np.load('S8n.npy')).float(); g=torch.Generator().manual_seed(0); sc=0
for i,k in enumerate(K): q=torch.randperm(N,generator=g); sc=sc+A[k][q][:,q]
H=lambda p:-(p*p.clamp(min=1e-12).log()).sum(1).mean().item()/5
for n,s in (('linear links',old),('averaged networks',S),('scrambled',sc)):
    p=torch.sigmoid(s+pri); p.fill_diagonal_(0); pn=norm(p); print(f'{n:18s}','links >.5 %d >.9 %d >.99 %d >.999 %d'%tuple((p>t).sum().item() for t in(.5,.9,.99,.999)),'| expected correct mass: sum p^2 %.0f of 13740 | effective candidates per link %.0f'%((pn*pn).sum().item(),np.exp(H(pn/1.)+0)))
# leave-one-recording-out: how strongly does recording k agree with links picked by the other seven?
for k in K:
    p=norm(torch.sigmoid(S-A[k]+pri)); so=old; print(k,'mean evidence at the picked links (p-weighted) %.3f, scrambled %.3f'%((p*A[k]).sum()/p.sum(),(p[torch.randperm(N,generator=g)]*A[k]).sum()/p.sum()))
