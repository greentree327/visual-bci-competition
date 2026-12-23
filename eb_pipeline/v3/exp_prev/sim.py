# positive control: same scoring, but "next 40 ms" taken inside the same trials (210-250 ms), so the right answer is known. If the order were fixed over rounds and the boundary behaved alike, real data should look like this.
from perm import *
torch.set_num_threads(1); m,al=sys.argv[1],float(sys.argv[2]); U=MICE[m]; X=raw_train(m); I=torch.arange(N); tot=0; rng=np.random.default_rng(0)
for s in range(4):
    x=X[s]; H=hist(x,42); Y=sq(x,42,50); H=H-H.mean((0,1)); H=(H/(H.std((0,1))+1e-6)).reshape(4*N,-1); Y=(Y-Y.mean((0,1))).reshape(4*N,U); pr=np.zeros_like(Y); h=rng.permutation(N); 
    for tr,te in((h[:N//2],h[N//2:]),(h[N//2:],h[:N//2])):
        a=(tr[:,None]*4+np.arange(4)).ravel(); b=(te[:,None]*4+np.arange(4)).ravel(); W=np.linalg.solve(H[a].T@H[a]+3e3*np.eye(H.shape[1]),H[a].T@Y[a]); pr[b]=H[b]@W
    a,b,c=gauss(Y,pr*al)
    mm=T(rng.random((N,4,1))<.2); E=permE(a,b,c); tot=tot+E; r=(E>E.diag()[:,None]).sum(1).float(); R=(tot>tot.diag()[:,None]).sum(1).float()
    print(m,al,'control: session',s+1,'top-1 %.3f median rank %.0f | sessions 1..%d summed: top-1 %.3f median rank %.0f top-100 %.3f'%((r<1).float().mean(),r.median(),s+1,(R<1).float().mean(),R.median(),(R<100).float().mean()),flush=True)
