# e6: slope de-biasing of in-sample priors. honest 2748-way hold-out-repeat-3. usage: e6.py mouse s view
from c3 import *
m=sys.argv[1]; s=int(sys.argv[2]); v=sys.argv[3] if len(sys.argv)>3 else 'b5'; rep=3
K3=[np.array([0,1,2])]*4; Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); y=T64(Zd[s][:,rep]); U=MICE[m]
Kcf=krr_cf(m,v,K3,'r3'); tr=[Zd[k][:,K3[k]] for k in range(4)]; HP=dict(rho=1.0,kap=0.25,sD=0.5)
Pin=load_raw('r3',-1)[m]; Pn=native(*Pin,v)
def gstar(E):
    e=T64(E[s]); e=e-e.mean(0); yy=y-y.mean(0); return float((yy*e).sum()/(e*e).sum())
def ev(nm,E,gs=(1.0,)):
    g0=gstar(E)
    for g in gs:
        E2=E.mean(1,keepdims=True)+g*(E-E.mean(1,keepdims=True))
        r=met(base_ll(y,templates_h(tr,s,E2,nbv,**HP))); print(m,s+1,v,f'{nm:26s} gamma {g:.2f} (g* {g0:.3f}) EB-h',fmt(r),flush=True)
ev('krr4',restack(Kcf,Zd,1,K3,lam=1.0))
ev('in native raw',np.repeat(Pn[...,0],1,0),(1.0,0.9))
ev('in native calib',restack(Pn,Zd,1,K3,lam=1.0),(1.0,0.9))
E1=restack(np.concatenate([Pn,Kcf],-1),Zd,1,K3,lam=1.0); ev('in native + krr4',E1,(1.0,0.95,0.9,0.85))
