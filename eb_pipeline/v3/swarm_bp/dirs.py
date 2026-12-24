from ck import *; from scipy.stats import kurtosis,skew
def dirn(y,sk=.03):
    e=y-y.mean(1,keepdims=True); W=np.einsum('nki,nkj->ij',e,e,optimize=True)/(3*len(y)); Bc=4*np.cov(y.mean(1).T); L=np.linalg.inv(np.linalg.cholesky(shr(W,sk))); ev,V=np.linalg.eigh(L@Bc@L.T); return L.T@V[:,0],W,Bc
if __name__=='__main__':
  for m in('mice1','mice2'):
    for s in(1,2,3,4):
        c=np.load(f'/dev/shm/g_{m}_{s}_0-250.npy').reshape(N,4,-1)**2-.375; x=raw(m,s,((0,250),)); z=np.zeros((N,4)); 
        for f in range(4): d,W,Bc=dirn(x[FO!=f]); d*=np.sign(d[np.abs(d).argmax()]) if f==0 else np.sign(d@d0); d0=d if f==0 else d0; z[FO==f]=x[FO==f]@d
        zz=(z-z.mean())/z.std(); rate=c.mean((0,1)); o=np.argsort(-abs(d0))[:8]; F=4*z.mean(1).var()/(z.var(1,ddof=1).mean())
        print(m,s,'F %.3f'%F,'skew %.2f kurt %.2f'%(skew(zz.ravel()),kurtosis(zz.ravel())),'top units (loading, spikes/trial, own F):',[(int(u),round(float(d0[u]),2),round(float(rate[u]),2),round(float(4*x[:,:,u].mean(1).var()/x[:,:,u].var(1,ddof=1).mean()),2)) for u in o])
        h=np.histogram(zz,np.arange(-3.5,3.6,.5))[0]; print('   hist',h)
