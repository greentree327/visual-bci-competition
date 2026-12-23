# 1) SNR of the carry-over signal; 2) round matching via drift; 3) exclusivity of matches
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
np.set_printoptions(linewidth=200,precision=4,suppress=True); N=2748; m=sys.argv[1]; rng=np.random.default_rng(0)
X=raw_train(m); U=MICE[m]
f=lambda a,b:np.stack([np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375) for x in X])
def drift(s,y):   # slow-drift score per trial: direction with most negative within-character repeat covariance (cross-fitted over characters)
    y=y.astype(np.float64); r=y-y.mean(1,keepdims=True); r-=0; g=y-y.mean((0,1)); out=np.zeros((N,4)); h=rng.permutation(N)
    for A,B in((h[:N//2],h[N//2:]),(h[N//2:],h[:N//2])):
        mu=g[A].mean(1); q=r[A].reshape(-1,U); C=q.T@q/len(q); 
        # total covariance over trials minus within would be repeat covariance; use generalized eig of within vs total
        t=g[A].reshape(-1,U); T=t.T@t/len(t); T=.95*T+.05*np.diag(np.diag(T)); L=np.linalg.cholesky(np.linalg.inv(T)); w,V=np.linalg.eigh(L.T@C@L); v=L@V[:,-1]; out[B]=g[B]@v*np.sign(v[np.abs(v).argmax()])
    return out
full=f(0,50); D=np.stack([drift(s,full[s]) for s in range(4)])
print(m,'drift score: within-char repeat corr per session',[round(float(np.mean([np.corrcoef(D[s][:,i],D[s][:,j])[0,1] for i in range(4) for j in range(i)])),3) for s in range(4)],'(blocks fully explaining it: -1/3 for 4 fixed levels, -0.25*4/... for 5)')
for s in range(4): print('  s',s+1,'kurtosis-like',round(float(((D[s]-D[s].mean())**4).mean()/D[s].var()**2),2),'quantiles',np.quantile((D[s]-D[s].mean())/D[s].std(),[.01,.1,.25,.5,.75,.9,.99]))
e=f(0,8); e-=e.mean((1,2),keepdims=True)
S=np.mean([np.cov(e[s].reshape(-1,U).T) for s in range(4)],0); S=.95*S+.05*np.diag(np.diag(S)); L=np.linalg.cholesky(np.linalg.inv(S)); z=e@L      # white
h=rng.permutation(N); 
def cc(ix): return np.mean([ (lambda A:(A+A.T)/2)(z[a][ix].mean(1).T@z[b][ix].mean(1)/len(ix)) for a in range(4) for b in range(a)],0)
Ca,Cb=cc(h[:N//2]),cc(h[N//2:]); w,V=np.linalg.eigh(Ca); te=np.einsum('ik,ij,jk->k',V,Cb,V)[::-1]
print('  carry-over signal: trace %.4f; top held-out eigenvalues'%np.trace((Ca+Cb)/2),te[:12],'x5 for matched rounds -> per-trial SNR %.3f'%(5*np.trace((Ca+Cb)/2)))
w,V=np.linalg.eigh((Ca+Cb)/2); P=V[:,-30:]*np.sqrt(np.maximum(w[-30:],0)*5/(1+np.maximum(w[-30:],0)*5))
g=z@P                                                       # Wiener-weighted signal space (uses all pairs' average only)
rk=np.argsort(np.argsort(D,2),2)
M=np.einsum('sniu,qnju->sqnij',g,g)
off=[(s,q) for s in range(4) for q in range(4) if s!=q]
A=np.mean([M[s,q] for s,q in off],0)
print('  early similarity by drift-rank (rows session a, cols session b), overall mean %.4f'%A.mean())
for s,q in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)):
    t=np.array([[M[s,q][(np.arange(N),rk[s].argsort(1)[:,i],rk[q].argsort(1)[:,j])].mean() for j in range(4)] for i in range(4)]); print('  s%d-s%d'%(s+1,q+1),np.array2string(t).replace('\n',';'),'se %.4f'%(M[s,q].std()/N**.5))
# exclusivity: products of two matches in different rows+cols vs same row
dif=[];sam=[]
for s,q in off:
    K=M[s,q]-0; t=K.sum((1,2)); r2=(K.sum(2)**2).sum(1); c2=(K.sum(1)**2).sum(1); d2=(K**2).sum((1,2)); sam.append((r2-d2)/48); dif.append((t**2-r2-c2+d2)/144)
sam=np.mean(sam,0); dif=np.mean(dif,0); print('  products: different row+col %.5f +- %.5f, same row %.5f +- %.5f (one shared predecessor for all rounds would give equal; one-to-one rounds: first > second)'%(dif.mean(),dif.std()/N**.5,sam.mean(),sam.std()/N**.5))
np.savez(f'f1_{m}.npz',D=D)
