"""Moments of the previous-character effect. Same character, different days: cov(early_i, any_j) = cov(g_early, g_any)/R, no own-character term if early carries none. Half-split over characters gives unbiased power."""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
N=2748; m=sys.argv[1]; X=raw_train(m); U=MICE[m]; rng=np.random.default_rng(0); sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375); W=[(0,3),(3,6),(6,8),(8,12),(12,16),(16,20),(20,26),(26,34),(34,42),(42,50)]; Z=[]
for a,b in W:
    y=np.stack([(lambda q:q-q.mean((0,1)))(sq(x,a,b)) for x in X]); r=y-y.mean(2,keepdims=True); S=np.einsum('sniu,sniv->uv',r,r)/(4*N*3); S=.95*S+.05*np.diag(np.diag(S)); Z.append(y@np.linalg.cholesky(np.linalg.inv(S)))
def cr(x,y,ix): sx=x[:,ix].sum(2); sy=y[:,ix].sum(2); tx,ty=sx.sum(0),sy.sum(0); return (tx.T@ty-np.einsum('snu,snv->uv',sx,sy))/(len(ix)*4*3*16)      # different days
def wi(x,y,ix): sx=x[:,ix].sum(2); sy=y[:,ix].sum(2); return (np.einsum('snu,snv->uv',sx,sy)-np.einsum('sniu,sniv->uv',x[:,ix],y[:,ix],optimize=True))/(len(ix)*4*12)   # same day, different trials
def pw(f,x,y):
    o=[]
    for _ in range(4): h=rng.permutation(N); o.append((f(x,y,h[:N//2])*f(x,y,h[N//2:])).sum())
    return np.mean(o)
print(m,'columns = windows (ms):',[(a*5,b*5) for a,b in W])
for e in(0,1,2): print(m,'early %d-%d: trace between days %.3f within day %.3f | squared cross-covariance with each window x1e4, BETWEEN days:'%(W[e][0]*5,W[e][1]*5,np.trace(cr(Z[e],Z[e],np.arange(N))),np.trace(wi(Z[e],Z[e],np.arange(N)))),[round(1e4*pw(cr,Z[e],z),2) for z in Z],'| WITHIN day:',[round(1e4*pw(wi,Z[e],z),2) for z in Z],flush=True)
for k in range(3,10): print(m,W[k],'own-character power trace between %.2f within %.2f'%(np.trace(cr(Z[k],Z[k],np.arange(N))),np.trace(wi(Z[k],Z[k],np.arange(N)))))
c=cr(np.concatenate(Z[:3],-1),np.concatenate(Z[:3],-1),np.arange(N)); w=np.linalg.eigvalsh((c+c.T)/2)[::-1]; print(m,'0-40 ms between-day covariance: top eigenvalues x5 (= size of the neighbour effect if 5 rounds)',(5*w[:12]).round(2),'bottom',(5*w[-3:]).round(2))
