"""Task-3 proxy (repeat 4 of one session is unknown) with the state carry-over evaluated per candidate character. usage: t3p.py mouse:session0 ...   env RHO NET TS"""
import sys,os; QQ=sys.argv[1:]; sys.argv=['x']
exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0]); DC_,G_img,U_,I_i,cf_,nll_,c0k=DC,G,U,I,cf,nll,c0
sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; NT=os.environ.get('NET','l3,l3s1,l3s2'); RHO_=float(os.environ.get('RHO','.45')); pri=np.log(5/N); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p
g4=lambda l,k=4,n=4*N:torch.stack([l[4*a:4*a+k].float().exp().sum(0) for a in range(N)])
def blk_(l,k): return torch.stack([g4(l,k)[:,[4*b+r for b in range(N)]] for r in range(k)]).sum(0)
A={}
for k in K:
    l=links(cum(load(*k)[0]),k[0],NT); M=g4(l); A[k]=torch.log(.36+.04*M.view(N,N,4).sum(2)); del l,M
print('order links ready',f'{time.time()-t0:.0f}s',flush=True); S=sum(A.values())
def state(c,mm):   # reps 0-2 known (mean of the other two removed), rep 3 unknown (raw, character removed per candidate)
    U=UN[mm]; W=((0,40),(40,110),(180,250),(40,250)); kn=torch.tensor([4*a+r for a in range(N) for r in range(3)]); un=torch.arange(N)*4+3; E=[];MU=[];X3=[]
    for a,z in W:
        x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); m=x[:,:3].mean(1); e=(x[:,:3]-(x[:,:3].sum(1,keepdims=True)-x[:,:3])/2).reshape(3*N,U); sd=e.std(0); mu=e.mean(0); E.append(T((e-mu)/sd)); MU.append(T(m/sd)); X3.append(T(x[:,3]/sd))
    n=3*N; f=E[3]; B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f); y=f-E[0]@B; ys=y.std(0); y=y/ys; sh=lambda C:.8*C+.2*torch.diag(torch.diag(C)); Cx,Cy=sh(f.T@f/n),sh(y.T@y/n); C=(E[1].T@E[2]+E[2].T@E[1])/2/n; ev,V=torch.linalg.eigh(C); X=RHO_*(V*ev.clamp(min=0))@V.T
    H=torch.linalg.solve(Cx,X); R=Cy-X.T@H; iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); ld=.5*(torch.logdet(Cy)-torch.logdet(R)); return kn,un,f,y,MU[3],(MU[3]-MU[0]@B)/ys,X3[3],(X3[3]-X3[0]@B)/ys,H,iR,iS,ld
q2=lambda M,Q:((M@Q)*M).sum(1)
for q in QQ:
    m,s=q.split(':'); s=int(s); k=(m,s+1); c=cum(load(*k)[0]); r_=globals()['RHO']; globals()['RHO']=0.; l=links(c,m,NT); globals()['RHO']=r_; kn,un,f,y,mf,my,xf,xy,H,iR,iS,ld=state(c,m); t_=TS[m]
    lk=l[kn][:,kn].float(); ph=f@H; Z=((ph@iR)@y.T-.5*q2(ph,iR)[:,None]-.5*q2(y,iR)+.5*q2(y,iS)+ld)*t_ if RHO_>0 else 0; lk=(lk+Z).clamp(max=12).exp().view(N,3,N,3).sum((1,3)); own=torch.log(1-.04*9+.04*lk); del lk,Z; p=norm(torch.sigmoid(S-A[k]+own+pri))
    ch=kn//4; E1=l[kn][:,un].float(); E2=l[un][:,kn].float().T; del l
    Rp0=torch.log(.4+.2*(E1.exp().T@(p[ch]/5))); Rs0=torch.log(.4+.2*(E2.exp().T@(p.T[ch]/5)))
    def quad(X_,M_,Q): return q2(X_,Q)[:,None]-2*(X_@Q)@M_.T+q2(M_,Q)[None]   # (x_j-mu_b)' Q (x_j-mu_b)
    a1=ph@iR; h=t_*(-.5*quad(xy,my,iR-iS)+ld); F_=(E1+t_*(a1@xy.T-.5*q2(ph,iR)[:,None])).clamp(max=30).exp(); G1=p[ch]/5*(-t_*(a1@my.T)).clamp(max=30).exp(); Rp=torch.log(.4+.2*h.clamp(-20,20).exp()*(F_.T@G1))
    HR=H@iR; a2=y@HR.T; h2=t_*(-.5*quad(xf,mf,HR@H.T)+ld); w2=t_*(-.5*q2(y,iR)+.5*q2(y,iS)); F2=(E2+t_*(a2@xf.T)+w2[:,None]).clamp(max=30).exp(); G2=p.T[ch]/5*(-t_*(a2@mf.T)).clamp(max=30).exp(); Rs=torch.log(.4+.2*h2.clamp(-20,20).exp()*(F2.T@G2)); del F_,F2,G1,G2
    z=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz'); fz=lambda a:c0k(torch.tensor(np.asarray(a).astype(np.float32))); H_=fz(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[{0:0,3:1}[s]]); Ng=fz(np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False)[f'T3r3_{s}_gaze']); P1=fz(z['g1s' if m=='mice1' else 'none']); V=[P1,H_,Ng]; b=None
    for lab,ms in {'v9':V,'+ order (old readout, new order)':V+[fz(Rp0),fz(Rs0)],'+ order with carry-over':V+[fz(Rp),fz(Rs)],'+ both readouts':V+[fz(Rp0),fz(Rs0),fz(Rp),fz(Rs)]}.items():
        C,w=cf_(ms); a=DC_.decide(C.numpy().astype(np.float32),G_img,mode='mbr_hung',T=1.0,U=U_)['assign']; o=U_[a,I_i]; b=o if b is None else b
        print(m,f's{s+1}',f'{lab:34s} nll {nll_(C):.4f} top1 {(a==I_i).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(v,2) for v in w.tolist()],flush=True)
