import numpy as np,torch; N=2748; S=torch.tensor(np.load('S8n.npy')); S.fill_diagonal_(0); pri=np.log(5/N); P=torch.sigmoid(S+pri); P.fill_diagonal_(0); L=(S.clamp(-3,5)); L=L-L.mean(1,keepdim=True)-L.mean(0)+L.mean(); g=torch.Generator().manual_seed(0)
for th in(.9,.97):
    a,b=torch.where(P>th); M=torch.zeros(N,N); M[a,b]=1; off=lambda X:(X>0)&~torch.eye(N,dtype=bool)&(M==0)&(M.T==0)
    def t(lab,X): k=off(X); v=L[k]; print(f'links>{th} {len(a)}',f'{lab:38s} pairs {k.sum().item()} mean evidence {v.mean():+.4f} +- {v.std()/len(v)**.5:.4f} share>.5 {(P[k]>.5).float().mean():.5f} (base {(P>.5).float().mean():.5f})')
    t('two steps ahead a->b->c: (a,c)',M@M); t('two steps back: (c,a)',(M@M).T); t('same predecessor',M.T@M); t('same successor',M@M.T); t('reverse (b,a)',M.T); q=torch.randperm(N,generator=g); t('random pairs',(M@M)[q][:,q])
# low-rank / community structure of the evidence matrix beyond single links: does evidence of days agree on a smooth component?
A=(L+L.T)/2; w=torch.linalg.eigvalsh(A); q=torch.randperm(N*N,generator=g); Z=L.flatten()[q].view(N,N); wz=torch.linalg.eigvalsh((Z+Z.T)/2); print('top eigenvalues real',w[-6:].numpy().round(1),'shuffled entries',wz[-6:].numpy().round(1))
