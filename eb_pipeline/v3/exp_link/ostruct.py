"""Structure of the recovered order (training labels + neural links only)."""
import numpy as np,torch; torch.set_num_threads(4); R='/home/user/data/official/train/'; N=2748; rng=np.random.default_rng(0)
t={(m,s):np.load(R+f'{m}/session{s}.npz',allow_pickle=False)['target'] for m in('mice1','mice2') for s in(1,2,3,4)}; ks=list(t); print('equal labels at the same row, most over file pairs (chance 4):',max(int((t[a]==t[b]).sum()) for a in ks for b in ks if a<b))
P=np.mean([np.load(f'ol_{m}_{s}.npz')['P'] for m,s in ks],0); np.fill_diagonal(P,0); print('P rows sum %.2f; links >.5: %d >.9: %d; sum P^2 %.0f of %d if known exactly'%(P.sum(1).mean(),(P>.5).sum(),(P>.9).sum(),(P**2).sum(),5*N))
def stats(P):
    Q=torch.tensor(P-P.mean(0)-P.mean(1)[:,None]+P.mean()); sv=torch.linalg.svdvals(Q)[:4].numpy(); ev=np.sort(torch.linalg.eigvalsh((Q+Q.T)/2).numpy()); return dict(sv=sv.round(2),eig_hi=ev[-3:].round(2),eig_lo=ev[:2].round(2),recip=float((P*P.T).sum()),two_step=float(((P@P)*P).sum()),common_succ=float(((P@P.T)**2).sum()-((P@P.T).diagonal()**2).sum()),two_back=float(((P@P)*P.T).sum()))
print('order   ',stats(P))
for k in range(3): q=np.array(P); q=q[:,rng.permutation(N)]; np.fill_diagonal(q,0); print('shuffled',stats(q))
d=(np.arange(N)[None]-np.arange(N)[:,None]); 
for nm,W in(('confident links',np.where(P>.7,P,0)),('all',P)):
    base=[]; 
    f=lambda W:(np.bincount((d%N).ravel(),W.ravel(),N))
    h=f(W); H=np.stack([f(W[:,p][p2]) for p,p2 in ((rng.permutation(N),rng.permutation(N)) for _ in range(6))]); print(nm,'label step: strongest',[(int(i) if i<N/2 else int(i)-N,round(float(h[i]),1)) for i in np.argsort(-h)[:4]],'shuffled max',H.max(1).round(1).tolist(),'| |step|<100:',round(float(h[:100].sum()+h[-99:].sum()),1),'shuffled',(H[:,:100].sum(1)+H[:,-99:].sum(1)).round(1).tolist())
    for M in(2,3,4,5,8,10,12): 
        g=lambda W:np.stack([[W[a::M,b::M].sum() for b in range(M)] for a in range(M)]); G=g(W); E=G.sum(1)[:,None]*G.sum(0)/G.sum(); 
        if nm[0]=='c': c2=((G-E)**2/E).sum(); print('   mod',M,'chi2 %.1f df %d'%(c2,(M-1)**2),end=';')
    print()
