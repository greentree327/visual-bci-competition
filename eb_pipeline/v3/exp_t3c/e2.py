# e2: EB variants on the honest KRR-only proxy (b5 view; repeat 3 blind in all sessions)
from c3 import *
m=sys.argv[1]; s=int(sys.argv[2]); v=sys.argv[3] if len(sys.argv)>3 else 'b5'; rep=3
K3=[np.array([0,1,2])]*4; Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); y=T64(Zd[s][:,rep])
Kcf=OWN.own_krr(Z,K3,K4); E=restack(Kcf,Zd,1,K3,lam=1.0); tr=[Zd[k][:,K3[k]] for k in range(4)]
tp=templates(tr,s,E,nbv); print(m,s+1,v,'A t3b_k            ',fmt(met(base_ll(y,tp))),flush=True)
tp0=dict(tp); tp0['T']=tp['e']; tp0['Vp']=tp['Vp']*0; print(m,s+1,v,'prior only (no EB)  ',fmt(met(base_ll(y,tp0))),flush=True)
for shr in (0.0,0.5,1.0):
    t2=templates_ms(tr,s,E,nbv,shr=shr); print(m,s+1,v,f'multi-session EB shr{shr}',fmt(met(base_ll(y,t2))),flush=True)
    if shr==0.0:
        for g,rd,vs in ((0.5,0.1,0.5),(0.5,0.1,2.0),(0.3,0.1,1.0),(0.7,0.1,1.0),(0.5,0.3,1.0),(0.5,0.03,1.0)):
            print(m,s+1,v,f'   ms g{g} ridge{rd} vscale{vs}',fmt(met(base_ll(y,t2,g=g,ridge=rd,vscale=vs))),flush=True)
