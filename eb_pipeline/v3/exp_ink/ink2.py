import numpy as np, torch
torch.set_num_threads(4)
imgs=np.load('/home/user/data/official/train/pictures.npz')['images'].astype(np.float32)/255
X=imgs.reshape(2748,-1); ink=(imgs>=.5).reshape(2748,-1).mean(1)
rng=np.random.default_rng(1); f2=rng.permutation(2748)%2
ic=ink-ink.mean(); F=np.c_[ic,ic**2,np.ones(2748)]
for m in ('mice1','mice2'):
    Z=np.load(f'/home/user/work/exp_enc/zc/Z_{m}_b5.npy'); P=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz')
    cnn=P['b5_cnn2_cf']; folds=P['folds']
    for s in range(4):
        Y4=Z[s]; Y=Y4.mean(1); nv=Y4.var(1,ddof=1).mean(0)/4
        def fev(p): return 1-(((Y-p)**2).mean(0)-nv).sum()/(Y.var(0)-nv).sum()
        lin=np.zeros_like(Y)
        for f in range(5):
            tr,te=folds!=f,folds==f
            K=torch.tensor(X[tr]@X[tr].T,dtype=torch.float64); K+=1000*torch.eye(len(K),dtype=torch.float64)
            mu=Y[tr].mean(0); a=torch.linalg.solve(K,torch.tensor(Y[tr]-mu,dtype=torch.float64)).numpy()
            lin[te]=X[te]@X[tr].T@a+mu
        out=[]
        for name,p in (('ridge',lin),('cnn',cnn[s])):
            res=Y-p; q=p.copy(); a0=a1=0
            w=1/np.maximum(nv,1e-6)
            for f in (0,1):
                tr,te=f2!=f,f2==f
                B=np.linalg.lstsq(F[tr],res[tr],rcond=None)[0]; q[te]=p[te]+F[te]@B
                for t,k in ((p[te],0),(q[te],1)):
                    d=-2*(Y[te]*w)@t.T+((t**2)*w).sum(1)[None]
                    r=(d.argmin(1)==np.arange(te.sum())).mean()/2
                    if k==0:a0+=r
                    else:a1+=r
            out.append(f"{name}: FEV {fev(p):.3f}->{fev(q):.3f} corr {np.corrcoef(ink,res.mean(1))[0,1]:+.2f} id {a0:.3f}->{a1:.3f}")
        print(m,'s%d'%(s+1),' || '.join(out),flush=True)
