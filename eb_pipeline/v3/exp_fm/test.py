# do the pretrained features predict what our cross-fitted encoder gets wrong? ridge on kernels, same character folds as the encoder; everything out of fold.
import numpy as np,sys,os,torch; torch.set_num_threads(4); m=sys.argv[1]; FE=sys.argv[2:]; N=2748; T=os.environ['SIC_TMP']
Z=np.load(T+f'Z_{m}_b5.npy').astype(np.float64); d=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz',allow_pickle=False); E=d['b5_cnn2_cf'].astype(np.float64); fo=d['folds'].astype(int)
c=lambda a:a-a.mean(-2,keepdims=True); Y=c(Z.mean(2)); E=c(E); y=Y.mean(0); e=E.mean(0); nv=(Z.var(2,ddof=1).mean(1)/4).mean(0)/4; R=y-e        # session mean of 16 trials
err0=((R**2).mean(0)-nv); sv=y.var(0)-nv; print(m,'encoder alone: FEV %.4f'%(1-err0.sum()/sv.sum()),flush=True)
def gram(F): F=torch.tensor(F.reshape(N,-1).astype(np.float32)); F-=F.mean(0); K=(F@F.T).double().numpy(); return K/np.trace(K)*N
img=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32); ims=torch.nn.functional.avg_pool2d(torch.tensor(img)[:,None],4).numpy(); Ks={'pixels':gram(ims)}
for f in FE: Ks[f]=gram(np.load(f+'.npy').astype(np.float32))
rng=np.random.default_rng(0)
def krr(K,Tg,tr,te,l): return K[np.ix_(te,tr)]@np.linalg.solve(K[np.ix_(tr,tr)]+l*np.eye(len(tr)),Tg[tr])
for k,K in Ks.items():
    for nm,Tg in (('from scratch',y),('on encoder errors',R)):
        P=np.zeros_like(y); ls=[]
        for f in np.unique(fo):
            te=np.flatnonzero(fo==f); tr=np.flatnonzero(fo!=f); p=rng.permutation(tr); iv,it=p[:500],p[500:]; g=[.03,.3,3,30,300,3000]; l=g[int(np.argmin([((krr(K,Tg,it,iv,l)-Tg[iv])**2).sum() for l in g]))]; ls.append(l); P[te]=krr(K,Tg,tr,te,l)
        if nm=='from scratch': print(m,k,nm,'FEV %.4f'%(1-((y-P)**2-nv).mean(0).sum()/sv.sum()),'ridge',ls,flush=True)
        else:
            a=((R**2)-(R-P)**2).sum(1); print(m,k,nm,'share of encoder error removed %.4f +- %.4f'%(a.mean()/err0.sum(),a.std()/N**.5/err0.sum()),'-> FEV %.4f'%(1-((R-P)**2-nv).mean(0).sum()/sv.sum()),'ridge',ls,flush=True)
