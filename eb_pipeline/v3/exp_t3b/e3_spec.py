# spectrum of the residual signal covariance (true mean - encoder prior): is the template error low-rank across units?
from lib import *
for m in ('mice1','mice2'):
    fs='b5'; nb=5; Z=getZ(m,fs); E=pred(m,f'{fs}_stack_cf'); D=Z.shape[-1]
    half=np.arange(2748)%2==0
    rw=[T64(Z[k])-T64(E[k])[:,None] for k in range(4)]
    A1,B1=crosscov([r[half] for r in rw]); A2,B2=crosscov([r[~half] for r in rw])
    S=ncov([T64(Z[k]) for k in range(4)])
    print(m,'D',D,'tr noise',float(torch.trace(S)),'tr A (shared resid)',float(torch.trace(A1)),float(torch.trace(A2)),'tr B (same-sess resid)',float(torch.trace(B1)),float(torch.trace(B2)))
    # signal total (no prior)
    As,Bs=crosscov([T64(Z[k]) for k in range(4)]); print('   total signal: shared',float(torch.trace(As)),'same-session',float(torch.trace(Bs)), ' => stack FEV(same-sess) ',1-float(torch.trace(B1+B2))/2/float(torch.trace(Bs)))
    for nm,M1,M2 in (('A',A1,A2),('B',B1,B2)):
        ev,V=torch.linalg.eigh((M1+M1.T)/2); V=V.flip(1); ev=ev.flip(0)
        cvv=torch.einsum('dk,de,ek->k',V,M2,V)             # honest variance along half-1 eigvecs, measured on half 2
        nz=torch.einsum('dk,de,ek->k',V,S,V)
        cs=torch.cumsum(cvv,0)/torch.trace(M2)
        print('  ',nm,'top ev (half1):',np.round(ev[:8].numpy(),3),'\n     honest var half2:',np.round(cvv[:8].numpy(),3),'noise var:',np.round(nz[:8].numpy(),2),
              '\n     cum frac honest at k=1,5,10,20,50,100,200:',[round(float(cs[k-1]),3) for k in (1,5,10,20,50,100,200)])
    # unit-level: per-unit-block share: fraction of tr(A) in block diagonal trivially 1; off-block correlation strength:
    d=torch.sqrt(torch.diag(A1).clamp_min(1e-9)); C=A2/d[:,None]/d[None]; U=D//nb
    blk=torch.kron(torch.eye(U),torch.ones(nb,nb)).bool()
    print('   mean honest corr within unit (off-diag bins): %.3f ; across units: %.4f ; rms across units %.4f'%(float(C[blk&~torch.eye(D).bool()].mean()),float(C[~blk].mean()),float((C[~blk]**2).mean().sqrt())))
