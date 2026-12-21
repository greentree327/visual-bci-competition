# e3: hierarchical shrinkage of EB signal covariances, honest KRR-only proxy (repeat 3 blind in all sessions)
from c3 import *
m=sys.argv[1]; s=int(sys.argv[2]); v=sys.argv[3] if len(sys.argv)>3 else 'b5'; rep=3
K3=[np.array([0,1,2])]*4; Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); y=T64(Zd[s][:,rep])
Kcf=krr_cf(m,v,K3,'r3'); E=restack(Kcf,Zd,1,K3,lam=1.0); tr=[Zd[k][:,K3[k]] for k in range(4)]
tp=templates(tr,s,E,nbv); AB=(tp['A'],tp['B']); print(m,s+1,v,'A t3b_k            ',fmt(met(base_ll(y,tp))),flush=True)
for rho,kap,sA,sD in ((0,0,1,1),(0.5,0,1,1),(1,0,1,1),(1,0.5,1,1),(1,1,1,1),(0.5,0.5,1,1),(1,0,1.5,1),(1,0,0.7,1),(1,0,1,2),(1,0,1,0.5),(1,0,1,0)):
    t2=templates_h(tr,s,E,nbv,rho,kap,sA,sD,AB=AB); print(m,s+1,v,f'h rho{rho} kap{kap} sA{sA} sD{sD}',fmt(met(base_ll(y,t2))),flush=True)
