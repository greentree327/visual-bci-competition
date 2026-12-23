import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
np.set_printoptions(linewidth=200,precision=4,suppress=True); N=2748
for m in MICE:
    X=raw_train(m)
    for nm,(a,b) in {'0-40ms':(0,8),'60-250ms':(12,50)}.items():
        Z=np.stack([np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375) for x in X]); Z=(Z-Z.mean((1,2),keepdims=True))/(Z.std((1,2),keepdims=True)+1e-6)
        C=np.zeros((4,4,4,4))
        for s in range(4):
            for q in range(4):
                for r in range(4):
                    for t in range(4): C[s,q,r,t]=(Z[s][:,r]*Z[q][:,t]).mean()
        off=[(s,q) for s in range(4) for q in range(4) if s!=q]
        print(m,nm,'covariance of repeat r (rows) with repeat t (cols) in ANOTHER session, same character\n',np.mean([C[s,q] for s,q in off],0),'\nsame session (off-diagonal)\n',np.mean([C[s,s] for s in range(4)],0),flush=True)
