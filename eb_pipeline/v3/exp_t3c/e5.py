# e5: in-sample (all-char, repeat-3-blind) CNN as prior, honest 2748-way hold-out-repeat-3 proxy. usage: e5.py mouse s view
from c3 import *
m=sys.argv[1]; s=int(sys.argv[2]); v=sys.argv[3] if len(sys.argv)>3 else 'b5'; rep=3
K3=[np.array([0,1,2])]*4; Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); y=T64(Zd[s][:,rep]); U=MICE[m]
Kcf=krr_cf(m,v,K3,'r3'); tr=[Zd[k][:,K3[k]] for k in range(4)]; HP=dict(rho=1.0,kap=0.25,sD=0.5)
Pin=load_raw('r3',-1)[m]
def ev(nm,E,both=True):
    r=met(base_ll(y,templates(tr,s,E,nbv))); print(m,s+1,v,f'{nm:34s} EB   ',fmt(r),flush=True)
    r=met(base_ll(y,templates_h(tr,s,E,nbv,**HP))); print(m,s+1,v,f'{nm:34s} EB-h ',fmt(r),flush=True)
E0=restack(Kcf,Zd,1,K3,lam=1.0); ev('krr4 (t3b_k)',E0)
if v in ('w4','b5'):
    Pn=native(*Pin,v); ev('in-sample CNN native only',restack(Pn,Zd,1,K3,lam=1.0)); ev('in native + krr4',restack(np.concatenate([Pn,Kcf],-1),Zd,1,K3,lam=1.0))
Pv=heads_to_view(Pin,m,v,Zd,K3); ev('in heads->view only',Pv[...,0]); E1=restack(np.concatenate([Pv,Kcf],-1),Zd,1,K3,lam=1.0); ev('in heads->view + krr4',E1)
if v in ('w4','b5'): ev('in native + heads->view + krr4',restack(np.concatenate([Pn,Pv,Kcf],-1),Zd,1,K3,lam=1.0))
# de-biasing check: mix E0 (cross-fitted, unbiased) and E1 (uses in-sample regressor with kept-mean targets)
for b in (0.5,0.75,1.25): ev(f'mix E0 + {b} (E1-E0)',E0+b*(E1-E0))
