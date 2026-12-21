from enc import *
t=time.time(); SP=shiftpc(); A=np.asarray(SP[40],np.float64); print('load',time.time()-t)
D=670; N=2748; x=np.random.randn(N,D); e=np.random.randn(N,D); Si=np.eye(D)
t=time.time(); B=np.random.randn(800,D); p=A@B; print('pred',time.time()-t)
t=time.time(); LL=mahal(x,e,Si); print('mahal',time.time()-t)
LL=torch.tensor(LL,dtype=torch.float32)
t=time.time(); lp=tsinkhorn(LL.clone(),12); print('sk',time.time()-t)
t=time.time(); torch.logsumexp(LL,1); print('lse',time.time()-t)
