import numpy as np; N=2748; n=4*N; K=[(m,s) for m in('mice1','mice2') for s in(1,2,3,4)]
A=[np.log(.36+.04*n*np.load(f'E_{m}_{s}.npy')).astype(np.float32) for m,s in K]; S=sum(A); np.fill_diagonal(S,-20); np.save('S8.npy',S); rng=np.random.default_rng(0)
pr=lambda S:1/(1+np.exp(-(S+np.log(5/N)))); P=pr(S)
# null: characters of each recording scrambled independently
Sn=0
for a in A: p=rng.permutation(N); Sn=Sn+a[p][:,p]
Pn=pr(Sn)
for t in(.5,.9,.99,.999): print('links with probability >',t,': real',(P>t).sum(),'scrambled',(Pn>t).sum(),'(true total about',5*N,')')
c=(P>.9); print('confident successors per character: ',np.bincount(c.sum(1),minlength=9)[:9],' predecessors:',np.bincount(c.sum(0),minlength=9)[:9]); print('reciprocal pairs',(c&c.T).sum())
print('expected number of links',P.sum(),'scrambled',Pn.sum())
for i,k in enumerate(K):
    Q=pr(S-A[i]); np.fill_diagonal(Q,0); h=Q>.9; e=np.exp(A[i][h]); print('leave out',k,'links >.9 from the other 7:',h.sum(),'mean likelihood ratio in the left-out one %.1f, median %.2f, base median %.2f'%(e.mean(),np.median(e),np.median(np.exp(A[i][::7]))),flush=True)
