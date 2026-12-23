src=open('/home/user/work/exp_fm/test.py').read().split("for k,K in Ks.items():")[0]; exec(src)
for k in FE:
    P=np.zeros_like(y)
    for f in np.unique(fo): te=np.flatnonzero(fo==f); P[te]=krr(Ks[k],y,np.flatnonzero(fo!=f),te,3.)
    b0=((y-e)**2).sum(1)
    for w in (.1,.2,.3): b=((y-(1-w)*e-w*P)**2).sum(1); a=b0-b; print(m,k,'weight',w,'share of encoder error removed %.4f +- %.4f'%(a.mean()/err0.sum(),a.std()/N**.5/err0.sum()),flush=True)
