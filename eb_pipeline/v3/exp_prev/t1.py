# is the 0-40 ms activity specific to the character (same predecessor every time)? training data only.
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
N=2748; A={}
for m in MICE:
    X=raw_train(m); A[m]={}
    for nm,(a,b) in {'0-20ms':(0,4),'20-40ms':(4,8),'0-40ms':(0,8),'60-250ms':(12,50)}.items():
        Z=np.stack([np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375) for x in X]); Z=(Z-Z.mean((1,2),keepdims=True))/(Z.std((1,2),keepdims=True)+1e-6); A[m][nm]=Z
        M=Z.mean(2); nv=Z.var(2,ddof=1).mean((0,1))                                   # M (4,N,U)
        cs=np.mean([(M[i]*M[j]).mean(0) for i in range(4) for j in range(i)],0)         # cross-session covariance = repeatable character-specific variance
        sh=np.mean([(M[i]*np.roll(M[j],1,0)).mean(0) for i in range(4) for j in range(i)],0)
        # identification: held-out repeat 4 against the mean of all other training trials, diagonal noise
        T=(Z.sum((0,2))[None]-Z[:,:,3])/15; r=[]
        for s in range(4):
            S=(Z[s][:,3]/nv)@T[s].T-.5*((T[s]**2)/nv).sum(1); r.append((S.argmax(1)==np.arange(N)).mean()); 
        rk=[(S>S[np.arange(N),np.arange(N)][:,None]).sum(1)]
        print(m,nm,'repeatable variance/total %.4f (shuffled %.4f)'%(cs.mean(),sh.mean()),'| single-trial top-1',np.round(r,4),'median rank',np.median(rk),flush=True)
