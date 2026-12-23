from ordlib import *
m=sys.argv[1]; U=MICE[m]; X=raw_train(m); e=np.stack([sq(x,0,8) for x in X]); e-=e.mean((1,2),keepdims=True); I=np.arange(N); R=e-e.mean(2,keepdims=True); L=np.linalg.cholesky(np.linalg.inv(sh(np.mean([np.cov(R[s].reshape(-1,U).T) for s in range(4)],0),.05))); e=(e@L).astype(np.float64); out={}
def sig(days,k):
    M=e[days].mean(2); M=M-M.mean(1,keepdims=True); n=len(days); C=sum(M[i].T@M[j] for i in range(n) for j in range(n) if i!=j)/(n*(n-1)*N); w,V=np.linalg.eigh((C+C.T)/2); w,V=w[::-1][:k],V[:,::-1][:,:k]; return np.maximum(w-.5*w[-1],1e-4),V
def lr(te,tr,w,V):
    a=(te-te.mean(0))@V; b=(tr-tr.mean(0))@V; va,vb=a.var(0),b.var(0); r=np.minimum(w/np.sqrt(va*vb),.9); a/=va**.5; b/=vb**.5; q=1-r*r; return ((a*r/q)@b.T-.5*(a*a*(r*r/q)).sum(1)[:,None]-.5*(b*b*(r*r/q)).sum(1)-.5*np.log(q).sum()).astype(np.float32)
for k in(3,6,12,25):
    o={'T2':lr(e[3].mean(1),e[:3].mean((0,2)),*sig([0,1,2],k))}
    for s in(0,3): d=[q for q in range(4) if q!=s]; o[f'T3_{s}']=lr(e[s][:,3],e[d].mean((0,2)),*sig(d,k))
    print(m,k,' | '.join('%s info %.3f +- %.3f median rank %.0f'%(n,(v:=E[I,I]-np.log(np.exp(E.astype(np.float64)).mean(1))).mean(),v.std()/N**.5,np.median((E>E[I,I][:,None]).sum(1))) for n,E in o.items()),flush=True); out.update({f'{n}_{k}':E.astype(np.float16) for n,E in o.items()})
np.savez(f'fp_{m}.npz',**out)
