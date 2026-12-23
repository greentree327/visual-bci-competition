"""Real Task-3 answers: order estimates PK_* from full3.py real, readout with the state carry-over per candidate character. env RHO NET"""
import sys,os; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; NT=os.environ.get('NET','l3,l3s1,l3s2'); RHO_=float(os.environ.get('RHO','.45')); RHO=0.
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
W3={'mice1':(1.05,.78),'mice2':(1.1,.76)}; c0_=lambda t:t-t.max(1,keepdim=True)[0]
def sink(C): P=torch.tensor(np.asarray(DC.sinkhorn_posterior(C.numpy().astype(np.float32),T=1.0)),dtype=torch.float32); return P/P.sum(1,keepdim=True)
def state(c,mm):   # 4 known repeats, Task-3 rows unknown (raw, character removed per candidate)
    U=UN[mm]; W=((0,40),(40,110),(180,250),(40,250)); kn=torch.arange(4*N); un=torch.arange(4*N,5*N); E=[];MU=[];X3=[]
    for a,z in W:
        x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32); xu=x[4*N:]; x=x[:4*N].reshape(N,4,U); m=x.mean(1); e=(x-(x.sum(1,keepdims=True)-x)/3).reshape(4*N,U); sd=e.std(0); mu=e.mean(0); E.append(T((e-mu)/sd)); MU.append(T(m/sd)); X3.append(T(xu/sd))
    n=4*N; f=E[3]; B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f); y=f-E[0]@B; ys=y.std(0); y=y/ys; sh=lambda C:.8*C+.2*torch.diag(torch.diag(C)); Cx,Cy=sh(f.T@f/n),sh(y.T@y/n); C=(E[1].T@E[2]+E[2].T@E[1])/2/n; ev,V=torch.linalg.eigh(C); X=RHO_*(V*ev.clamp(min=0))@V.T
    H=torch.linalg.solve(Cx,X); R=Cy-X.T@H; iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); ld=.5*(torch.logdet(Cy)-torch.logdet(R)); return kn,un,f,y,MU[3],(MU[3]-MU[0]@B)/ys,X3[3],(X3[3]-X3[0]@B)/ys,H,iR,iS,ld
q2=lambda M,Q:((M@Q)*M).sum(1)
from scipy.optimize import linear_sum_assignment
GI=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; Ut=DC.build_utility(GI,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(Ut,100)
for k in [(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]:
    m=k[0]; PT=torch.tensor(np.load(f'/home/user/work/exp_ord2/PT3_{m}_{k[1]-1}.npy').astype(np.float32)); c=cum(np.concatenate([load(*k)[0],load(*k,'t3')[0]])); l=links(c,m,NT); kn,un,f,y,mf,my,xf,xy,H,iR,iS,ld=state(c,m); t_=TS[m]; p=torch.tensor(np.load(f'PK_{m}_{k[1]}.npy')); ph=f@H
    ch=kn//4; E1=l[kn][:,un].float(); E2=l[un][:,kn].float().T; tt=l[un][:,un].float().exp(); tt[torch.arange(N),torch.arange(N)]=0; q_=PT; Tp=.2*((q_.T@tt).T@(p/5)); Ts=.2*((q_.T@tt.T).T@(p.T/5)); del l,tt
    def quad(X_,M_,Q): return q2(X_,Q)[:,None]-2*(X_@Q)@M_.T+q2(M_,Q)[None]   # (x_j-mu_b)' Q (x_j-mu_b)
    a1=ph@iR; h=t_*(-.5*quad(xy,my,iR-iS)+ld); F_=(E1+t_*(a1@xy.T-.5*q2(ph,iR)[:,None])).clamp(max=30).exp(); G1=p[ch]/5*(-t_*(a1@my.T)).clamp(max=30).exp(); Rp=torch.log(1e-3+Tp+.2*h.clamp(-20,20).exp()*(F_.T@G1))
    HR=H@iR; a2=y@HR.T; h2=t_*(-.5*quad(xf,mf,HR@H.T)+ld); w2=t_*(-.5*q2(y,iR)+.5*q2(y,iS)); F2=(E2+t_*(a2@xf.T)+w2[:,None]).clamp(max=30).exp(); G2=p.T[ch]/5*(-t_*(a2@mf.T)).clamp(max=30).exp(); Rs=torch.log(1e-3+Ts+.2*h2.clamp(-20,20).exp()*(F2.T@G2)); del F_,F2,G1,G2
    w=W3[m]; P=sink(c0_(PT.clamp(min=1e-12).log())+w[0]*c0_(Rp)+w[1]*c0_(Rs)); assert torch.isfinite(P).all(); r,cc=linear_sum_assignment(-(P.numpy()@Ut.T).astype(np.float64)); o=np.empty(N,int); o[r]=cc; z=np.load(f'real12_{m}_{k[1]}.npz'); eo=(P.numpy()*Ut[o]).sum(1).mean(); print(k,'mean max posterior v9 %.3f, plain readout %.3f, carry-over %.3f | expected OCF %.2f | changed vs plain %.3f'%(PT.max(1)[0].mean(),z['P'].max(1).mean(),P.max(1)[0].mean(),eo,(o!=z['crisp']).mean()),flush=True); np.savez(f'real12c_{m}_{k[1]}.npz',P=P.numpy(),crisp=o)
