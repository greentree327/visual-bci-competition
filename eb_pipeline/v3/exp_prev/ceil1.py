# realistic single-link evidence: held-out 40 ms -> next 40 ms link inside trials (repeats 1-3), trial i vs candidate trial c, characters relabelled at random so picture similarity does not leak
from ordlib import *
m=sys.argv[1]; U=MICE[m]; X=raw_train(m); rng=np.random.default_rng(0); o={}
for s in(0,3):
    x=X[s]; H=hist(x,42); Y=sq(x,42,50); H=H-H.mean((0,1)); H=(H/(H.std((0,1))+1e-6)).reshape(4*N,-1); Y=(Y-Y.mean((0,1))).reshape(4*N,U); pr=np.zeros_like(Y); h=rng.permutation(N)
    for tr,te in((h[:N//2],h[N//2:]),(h[N//2:],h[:N//2])):
        a=(tr[:,None]*4+np.arange(4)).ravel(); b=(te[:,None]*4+np.arange(4)).ravel(); W=np.linalg.solve(H[a].T@H[a]+3e3*np.eye(H.shape[1]),H[a].T@Y[a]); pr[b]=H[b]@W
    a,b,c=gauss(Y,pr*.7); bb=.5*(b**2).sum(1)
    for r in range(3):
        j=torch.arange(N)*4+r; pi=T(rng.permutation(N)); S=(a[j]@b[j].T+c[j][:,None]-bb[j])[pi][:,pi]; S[:,T(rng.random(N)<.2)]=0; o[f'{s}_{r}']=S.half().numpy(); print(m,s+1,r,'true link LLR %.2f'%S.diag().mean(),flush=True)
np.savez(f'ceil_{m}.npz',**o)
