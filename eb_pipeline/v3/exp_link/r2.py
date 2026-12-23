import numpy as np; N=2748
def tr(E,cl): L=np.log(E*N/4+.3); np.fill_diagonal(L,0); L-=L.mean(1,keepdims=True); L-=L.mean(0); L=L.clip(-9,cl); np.fill_diagonal(L,0); return L-L.mean()
K=[(m,s) for m in('mice1','mice2') for s in(1,2,3,4)]; A={k:tr(np.load(f'E_{k[0]}_{k[1]}.npy'),3) for k in K}; z=lambda a,b:float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())*N)
rng=np.random.default_rng(0); p=rng.permutation(N)
print('agreement z of character-pair links: forward | reversed direction | scrambled')
for i,a in enumerate(K):
    for b in K[i+1:]: print(a,b,'%.1f | %.1f | %.1f'%(z(A[a],A[b]),z(A[a],A[b].T),z(A[a],A[b][p][:,p])),flush=True)
