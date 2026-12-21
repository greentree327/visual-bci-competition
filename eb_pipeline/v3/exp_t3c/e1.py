# e1: KRR-only ablation of the direct single-trial re-stack (b5 view), repeat-3-blind in ALL sessions. honest 2748-way.
from c3 import *
m=sys.argv[1]; s=int(sys.argv[2]); v='b5'; rep=3
K3=[np.array([0,1,2])]*4; Z,mu,sd=view_Z(m,v); nbv=5; Zd=Z.reshape(4,2748,4,-1); y=Zd[s][:,rep]
t=time.time(); Kcf=OWN.own_krr(Z,K3,K4); print('krr_cf',time.time()-t,flush=True)
E=restack(Kcf,Zd,1,K3,lam=1.0); tp=templates([Zd[k][:,K3[k]] for k in range(4)],s,E,nbv); LLa=base_ll(T64(y),tp)
print(m,s+1,'A t3b_k(b5)      ',fmt(met(LLa)),flush=True)
LINS=((500,5000),(1500,15000),(5000,50000),(15000,150000),(1500,1500),(500,500),(150,150))
t=time.time(); Kin=krr_in(Z,K3,LINS); print('krr_in',time.time()-t,flush=True)
yb=np.stack([Zd[k][:,K3[k]].mean(1) for k in range(4)],-1)        # N,D,4
ybs=yb[...,[s]]; ybo=yb[...,[k for k in range(4) if k!=s]]
def run(nm,X,**kw):
    LL,Ws=dsr_ll(X,y,ret=True,**kw); W=torch.stack(Ws).mean(0)
    print(m,s+1,f'{nm:28s}',fmt(met(LL)),'| mean w',np.round(W.mean(0).numpy(),3),flush=True); return LL
for lam in (30.,300.,3000.): run(f'B krr_cf lam{lam:g}',Kcf[s],lam=lam)
run('B0 E_t3b only',E[s][...,None],lam=300.)
run('B1 tpT only',tp['T'].numpy()[...,None],lam=300.)
X=np.concatenate([Kcf[s],ybs],-1); run('C krr_cf+ybs',X)
X=np.concatenate([Kcf[s],ybs,ybo],-1); run('C2 krr_cf+ybs+ybo',X)
X=np.concatenate([Kcf[s],Kin[s]],-1); run('D krr_cf+krr_in',X)
X=np.concatenate([Kcf[s],Kin[s],ybs,ybo],-1)
for lam in (100.,300.,1000.,3000.): run(f'D2 krr_cf+krr_in+yb lam{lam:g}',X,lam=lam)
X=np.concatenate([Kin[s],ybs,ybo],-1); run('D3 krr_in+yb',X)
X=np.concatenate([tp['T'].numpy()[...,None],Kin[s],ybs,ybo],-1); run('D4 tpT+krr_in+yb',X)
