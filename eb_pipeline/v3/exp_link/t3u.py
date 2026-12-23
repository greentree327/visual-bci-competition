"""Task-3 proxy (repeat 4 of one session is unknown) with the state carry-over evaluated per candidate character. usage: t3p.py mouse:session0 ...   env RHO NET TS"""
import sys,os; QQ=sys.argv[1:]; sys.argv=['x']
exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0]); DC_,G_img,U_,I_i,cf_,nll_,c0k=DC,G,U,I,cf,nll,c0
sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; NT=os.environ.get('NET','l3,l3s1,l3s2'); RHO_=float(os.environ.get('RHO','.45')); pri=np.log(5/N); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p
PT={k:torch.tensor(np.load(f'/home/user/work/exp_ord2/PT3_{k[0]}_{k[1]-1}.npy').astype(np.float32)) for k in K}; U3=1
I_=torch.arange(N); n4=4*N; pri=np.log(5/N); gs=lambda l:l.view(N,4,N,4).sum((1,3)); c0_=lambda t:t-t.max(1,keepdim=True)[0]; CK=_os.environ.get('CK','single')
SG={('mice2',4):1,('mice1',2):1,('mice1',1):-1,('mice1',4):-1,('mice2',2):-1,('mice1',3):1,('mice2',1):1,('mice2',3):1}
def ckq(k):
    if CK=='none': return torch.full((n4,5),.2)
    if CK=='joint' and k in K: w=torch.tensor(np.load(_os.environ['JF'])[f'g_{k[0]}_{k[1]}']).view(n4,5,3).sum(2).clamp(min=1e-6)**.5; return w/w.sum(1,keepdim=True)
    q=torch.tensor(np.load(f'clk1/clk_{k[0]}_{k[1]}.npy')).float().view(n4,5,3).sum(2); return q if SG[k]>0 else q.flip(1)
def bal(l,w):
    v=torch.ones(n4); W=w.sum()
    for _ in range(4): u=W/(l@(w*v)).clamp(min=1e-3); v=W/(l.T@(w*u)).clamp(min=1e-3)
    return u,v
def prep(k):   # -> per-round evidence (5,N,N) from the known repeats, and the round-free Task-3 part
    global CUR; CUR=k; c=cum(np.concatenate([load(*k)[0],load(*k,'t3')[0]])); l=links(c,k[0],NT); CUR=None; l=l.float().exp_(); q=PT[k]; t=l[n4:,n4:].clone(); t[I_,I_]=0; T3=.04*(l[:n4,n4:].view(N,4,N).sum(1)@q+(l[n4:,:n4].view(N,N,4).sum(2).T@q).T+q.T@t@q); lk=l[:n4,:n4].clone(); del l,t; Q=ckq(k); m=Q.view(N,4,5).sum(1).clamp(max=1); e=[]
    for r in range(5): w=Q[:,r]; u,v=bal(lk,w); ms=(1-m[:,r][:,None]*m[:,r]).clamp(min=0) if CK!='none' else .36; e.append(ms*(T3/.36 if U3 else 1.)+gs((lk*(w*u)[:,None])*(w*v)))   # an unseen repeat is a Task-3 trial
    return torch.log(torch.stack(e)+1e-3).to(torch.float16)
def order(J): S=torch.logsumexp(J,0)-np.log(5); p=norm(torch.sigmoid(S+pri)).clamp(max=1); return p*torch.softmax(J,0)
RHO=RHO_; import tempfile; EP={k:prep(k) for k in K}; print('order ready',f'{time.time()-t0:.0f}s',flush=True)
def state(c,mm):   # reps 0-2 known (mean of the other two removed), rep 3 unknown (raw, character removed per candidate)
    U=UN[mm]; W=((0,40),(40,110),(180,250),(40,250)); kn=torch.tensor([4*a+r for a in range(N) for r in range(3)]); un=torch.arange(N)*4+3; E=[];MU=[];X3=[]
    for a,z in W:
        x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); m=x[:,:3].mean(1); e=(x[:,:3]-(x[:,:3].sum(1,keepdims=True)-x[:,:3])/2).reshape(3*N,U); sd=e.std(0); mu=e.mean(0); E.append(T((e-mu)/sd)); MU.append(T(m/sd)); X3.append(T(x[:,3]/sd))
    n=3*N; f=E[3]; B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f); y=f-E[0]@B; ys=y.std(0); y=y/ys; sh=lambda C:.8*C+.2*torch.diag(torch.diag(C)); Cx,Cy=sh(f.T@f/n),sh(y.T@y/n); C=(E[1].T@E[2]+E[2].T@E[1])/2/n; ev,V=torch.linalg.eigh(C); X=RHO_*(V*ev.clamp(min=0))@V.T
    H=torch.linalg.solve(Cx,X); R=Cy-X.T@H; iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); ld=.5*(torch.logdet(Cy)-torch.logdet(R)); return kn,un,f,y,MU[3],(MU[3]-MU[0]@B)/ys,X3[3],(X3[3]-X3[0]@B)/ys,H,iR,iS,ld
CD=float(os.environ.get('CD','1'))
q2=lambda M,Q:((M@Q)*M).sum(1)
for qq in QQ:
    m,s=qq.split(':'); s=int(s); k=(m,s+1); c=cum(load(*k)[0]); RHO=0.; PVS=PV; PV=0.; TBS=TB; TB=0.; l=links(c,m,NT); RHO=RHO_; PV=PVS; TB=TBS; kn,un,f,y,mf,my,xf,xy,H,iR,iS,ld=state(c,m); t_=TS[m]; J=sum(e.float() for x,e in EP.items() if x!=k)
    ch_=kn//4; ph=f@H; import pv3; pp,wk,mu_,wu=pv3.pv3(c[(4*np.arange(N)[:,None]+np.arange(3)).flatten()],c[4*np.arange(N)+3],m,s+1,PV,TS[m]); pq=.5*(pp*pp).sum(1)[:,None]; Z=((ph@iR)@y.T-.5*q2(ph,iR)[:,None]-.5*q2(y,iR)+.5*q2(y,iS)+ld)*t_; Z+=(pp@wk.T-pq)[ch_]; import tl3; Gt,qt,Bt,pt=tl3.tl3(c,m,s+1,TB,True); Z+=(Gt@Bt[kn].T-qt[:,None])[ch_]-(Gt[ch_]*pt[kn]).sum(1)[:,None]; Lk=(l[kn][:,kn].float()+Z).clamp(max=12).exp(); del Z; E1=l[kn][:,un].float()+(Gt@Bt[un].T-qt[:,None])[ch_]-(Gt[ch_]*pt[kn]).sum(1)[:,None]; E2=l[un][:,kn].float().T; del l; ch=kn//4; Rg={}
    def quad(X_,M_,Q): return q2(X_,Q)[:,None]-2*(X_@Q)@M_.T+q2(M_,Q)[None]
    a1=ph@iR; h=(t_*(-.5*quad(xy,my,iR-iS)+ld)).clamp(-20,20).exp(); F1=(E1+t_*(a1@xy.T-.5*q2(ph,iR)[:,None])+(pp@wu.T-pq)[ch]).clamp(max=30).exp(); g1=(-t_*(a1@my.T)-(pp@mu_.T)[ch]).clamp(max=30).exp(); HR=H@iR; a2=y@HR.T; h2=(t_*(-.5*quad(xf,mf,HR@H.T)+ld)).clamp(-20,20).exp(); w2=t_*(-.5*q2(y,iR)+.5*q2(y,iS)); F2=(E2+t_*(a2@xf.T)+w2[:,None]).clamp(max=30).exp(); g2=(-t_*(a2@mf.T)+CD*(Bt[kn]@Gt.T-qt)).clamp(max=30).exp(); h2=h2*(-CD*(pt[un]@Gt.T)).exp(); out={}
    CLK=torch.tensor(np.load(f'clk3_{m}_{s+1}.npy')).float().view(3*N,5,3).sum(2); CLK=CLK if SG[k]>0 else CLK.flip(1); n3=3*N
    for lab,Q,JJ in(('no clock in this session',torch.full((n3,5),.2),J),('clock',CLK,J)):
        ms=(1-Q.view(N,3,5).sum(1)).clamp(min=.01); ms=ms/ms.sum(1,keepdim=True)*2; e=[]; uv=[]
        for r in range(5):
            w=Q[:,r]; v=torch.ones(n3); W=w.sum()
            for _ in range(4): u=W/(Lk@(w*v)).clamp(min=1e-3); v=W/(Lk.T@(w*u)).clamp(min=1e-3)
            pm=ms[:,r]/2*2; pr_=1-ms[:,r].clamp(max=1); e.append(torch.log((1-pr_[:,None]*pr_).clamp(min=0)+1e-3+((Lk*(w*u)[:,None])*(w*v)).view(N,3,N,3).sum((1,3)))); uv.append((u,v,W))
        Jx=JJ+torch.stack(e); Jx[:,I_,I_]=-9; R=order(Jx); A_=0;B_=0; mc=ms/2     # mc: probability that the unknown trial sits in round r, for each candidate character
        for r in range(5):
            u,v,W=uv[r]; w=Q[:,r]; x1=W/(E1.exp().T@(w*u)).clamp(min=1e-3); x2=W/(E2.exp().T@(w*v)).clamp(min=1e-3); A_=A_+mc[:,r]*(.4+h*((F1*(w*u)[:,None]*x1).T@(R[r][ch]*g1))); B_=B_+mc[:,r]*(.4+h2*((F2*(w*v)[:,None]*x2).T@(R[r].T[ch]*g2)))
        out[lab]=(torch.log(A_),torch.log(B_))
    z=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz'); fz=lambda a:c0k(torch.tensor(np.asarray(a).astype(np.float32))); H_=fz(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[{0:0,3:1}[s]]); Ng=fz(np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False)[f'T3r3_{s}_gaze']); P1=fz(z['g1s' if m=='mice1' else 'none']); V=[P1,H_,Ng]; b=None
    for lab,ms_ in {'v9':V,**{x:V+[fz(p),fz(q)] for x,(p,q) in out.items()}}.items():
        C,w=cf_(ms_); a=DC_.decide(C.numpy().astype(np.float32),G_img,mode='mbr_hung',T=1.0,U=U_)['assign']; o=U_[a,I_i]; b=o if b is None else b
        print(m,f's{s+1}',f'{lab:28s} nll {nll_(C):.4f} top1 {(a==I_i).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(v,2) for v in w.tolist()],flush=True)
