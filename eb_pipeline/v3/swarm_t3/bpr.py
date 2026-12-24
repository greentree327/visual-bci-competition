"""Task-3 read-out. ours(): formula of t3u.py/real10.py. BP: joint belief propagation of round matchings, trial->round permutations and identities of the unknown trials (one-to-one).
D: dict R, Lk (RN,RN) LR; F1,g1,h1: LR(known i -> unknown u, u's character = b) = F1[i,u] g1[i,b] h1[u,b]; F2,g2,h2: LR(unknown u of character a -> known j) = F2[j,u] g2[j,a] h2[u,a]; T (N,N) LR unknown->unknown; clk (RN,5)"""
import numpy as np,torch,time,sys; from itertools import permutations
torch.set_num_threads(1); torch.set_flush_denormal(True); N=2748; I_=torch.arange(N); P5=torch.tensor(list(permutations(range(5))))   # P5[p,r]=item in round r
def norm5(p):
    for _ in range(8): p*=5/p.sum(1,keepdim=True); p*=5/p.sum(0,keepdim=True)
    return p.clamp_(max=1)
def mv(l,y): return torch.cat([l[a:a+1024].float()@y for a in range(0,len(l),1024)])
def mtv(l,y): return sum(l[a:a+1024].float().T@y[a:a+1024] for a in range(0,len(l),1024))
def ours(D,J,su=None):
    torch.set_flush_denormal(True); torch.set_num_threads(1)
    R=D['R']; n=R*N; ch=torch.arange(n)//R; Q=D['clk']; Lk=D['Lk']; one=torch.ones(1,1); g1,h1,g2,h2=[D.get(k,one) for k in('g1','h1','g2','h2')]
    ms=(1-Q.view(N,R,5).sum(1)).clamp(min=.01); ms=ms/ms.sum(1,keepdim=True)*(5-R); W=Q.sum(0); u,v=torch.ones(n,5),torch.ones(n,5)
    for _ in range(4): u=W/mv(Lk,Q*v).clamp(min=1e-3); v=W/mtv(Lk,Q*u).clamp(min=1e-3)
    Jx=J.float().clone()
    for r in range(5):
        pr=1-ms[:,r].clamp(max=1); a_,b_=Q[:,r]*u[:,r],Q[:,r]*v[:,r]; Jx[r]+=torch.log((1-pr[:,None]*pr).clamp(min=0)+1e-3+torch.cat([((Lk[R*a:R*a+256*R].float()*a_[R*a:R*a+256*R,None])*b_).view(-1,R,N,R).sum((1,3)) for a in range(0,N,256)]))
    Jx[:,I_,I_]=-9; ls=torch.logsumexp(Jx,0); p=torch.sigmoid(ls-np.log(5)+np.log(5/N)); p.fill_diagonal_(0); p=norm5(p)
    for r in range(5): Jx[r]=p*(Jx[r]-ls).exp()
    if su is not None: a_=np.arange(N); print('   order (7 other recordings + known trials of this one): sum p2/5N %.3f, mass on true links %.3f, right round %.3f'%((p*p).sum()/5/N,np.mean([p[a_,su[r]].mean() for r in range(5)]),np.mean([Jx[r][a_,su[r]].mean() for r in range(5)])),flush=True)
    Rr=Jx; Rr[Rr<1e-10]=0; del ls,p; mc=ms/ms.sum(1,keepdim=True); A=0;B=0;AB=0; s1,s2=(D['F1']*0+1 if False else D['E1'] if 'E1' in D else D['F1']),(D['E2'] if 'E2' in D else D['F2'])
    for r in range(5):
        wu,wv=Q[:,r]*u[:,r],Q[:,r]*v[:,r]; x1=W[r]/(mtv(s1,wu)).clamp(min=1e-3); x2=W[r]/(mtv(s2,wv)).clamp(min=1e-3)
        rp=lambda x,t:x if x.numel()==1 else (x[t::R].float().exp_() if D.get('log') else x[t::R].float()); a=.4+h1*sum((rp(D['F1'],t)*wu[t::R,None]*x1).T@(Rr[r]*rp(g1,t)) for t in range(R)); b=.4+h2*sum((rp(D['F2'],t)*wv[t::R,None]*x2).T@(Rr[r].T*rp(g2,t)) for t in range(R)); A=A+mc[:,r]*a; B=B+mc[:,r]*b; AB=AB+mc[:,r]*a*b
    return torch.log(A),torch.log(B),torch.log(AB)
def match(E,it=25,nu=None):   # E>=0 weights; returns cavity messages mu (row), nu (col)
    nu=torch.full_like(E,1/len(E)) if nu is None else nu
    for _ in range(it):
        x=E*nu; mu=1/(x.sum(1,keepdim=True)-x).clamp(min=1e-20); x=E*mu; nu=1/(x.sum(0,keepdim=True)-x).clamp(min=1e-20)
    return mu,nu
def expn(L): return (L-L.max(1,keepdim=True)[0]).clamp(min=-60).exp()
class BP:
    def __init__(s,D,J,C,damp=.3,use_T=True):   # C (N unknown trials, N characters): visual log evidence, calibrated
        s.D,s.J,s.C,s.damp=D,J,C,damp; s.R=D['R']; s.T=D['T'] if use_T and 'T' in D else None; s.M=[torch.ones(N,5,5),torch.ones(N,5,5)]; s.MU=[[None]*5,[None]*5]; s.logS=torch.zeros(N,N); s.setw(); s.lc=torch.zeros(N,5,5); s.lc[:,:s.R]=torch.log(D['clk'].view(N,s.R,5).clamp(min=1e-6)); s.su=None; s.stat={}
    def setw(s):
        E=expn(s.C+s.logS); _,nu=match(E,40); w=s.C.sub(s.C.max(1,keepdim=True)[0]).clamp(min=-60).exp()*nu; s.w=w/w.sum(0,keepdim=True); m,_=match(E,1,nu); t=(E*m*nu).clamp(max=1e9); s.post=(t/(1+t)).half()
    def mu_(s,d,r): return s.MU[d][r].float().exp()
    def om(s,r): x=s.w; x=x*s.mu_(0,r) if s.MU[0][r] is not None else x; x=x*s.mu_(1,r) if s.MU[1][r] is not None else x; return x.sum(0)
    def step(s):
        torch.set_flush_denormal(True); torch.set_num_threads(1)
        R=s.R; D=s.D; n=R*N; ch=torch.arange(n)//R; W=torch.zeros(N,5,5); G=s.lc+torch.log(s.M[0].clamp(min=1e-4))+torch.log(s.M[1].clamp(min=1e-4)); own=torch.stack([s.om(r) for r in range(5)],1); G[:,R]=torch.log(own.clamp(min=1e-6))
        for q in range(120):
            it=P5[q]; g=torch.stack([G[:,it[r],r] for r in range(5)],1); t=g.sum(1,keepdim=True); 
            if q==0: tot=torch.empty(N,120)
            tot[:,q]=t[:,0]
        mx=tot.max(1,keepdim=True)[0]
        for q in range(120):
            it=P5[q]
            for r in range(5): W[:,it[r],r]+=(tot[:,q]-mx[:,0]-G[:,it[r],r]).exp()   # weight of 'item in round r' without that slot's own factor
        s.W=W; s.G=G; S=0; mass=0; ncert=0; g1,h1,g2,h2=[D.get(k) for k in('g1','h1','g2','h2')]; mm=lambda x,y:x if y is None else x*y; clk=s.lc.exp(); NM=[torch.ones(N,5,5),torch.ones(N,5,5)]
        for r in range(5):
            q0=W[:,:,r]*clk[:,:,r]*s.M[1][:,:,r]; q1=W[:,:,r]*clk[:,:,r]*s.M[0][:,:,r]
            U0=s.w if s.MU[1][r] is None else s.w*s.mu_(1,r); U1=s.w if s.MU[0][r] is None else s.w*s.mu_(0,r); U0=U0*W[:,R,r]; U1=U1*W[:,R,r]; z0=q0[:,:R].sum(1)+q0[:,R+1:].sum(1)+U0.sum(0); z1=q1[:,:R].sum(1)+q1[:,R+1:].sum(1)+U1.sum(0); q0=q0/z0[:,None]; q1=q1/z1[:,None]; U0=U0/z0; U1=U1/z1; U0[U0<1e-10]=0; U1[U1<1e-10]=0; a0=q0[:,R+1:].sum(1); a1=q1[:,R+1:].sum(1); k0,k1=q0[:,:R].reshape(n),q1[:,:R].reshape(n)
            L=torch.cat([((D['Lk'][R*a:R*a+256*R].float()*k0[R*a:R*a+256*R,None])*k1).view(-1,R,N,R).sum((1,3)) for a in range(0,N,256)])+a0[:,None]+a1-a0[:,None]*a1+1e-6; X1,X0=mm(U1,h1),mm(U0,h2); rp=lambda x,t:None if x is None else (x[t::R].float().exp_() if D.get('log') else x[t::R].float())
            KX=[[],[]]
            for t in range(R): z=mm(rp(D['F1'],t)@X1,rp(g1,t)); L+=z*k0[t::R,None]; KX[0].append(z); z=mm(rp(D['F2'],t)@X0,rp(g2,t)); L+=(z*k1[t::R,None]).T; KX[1].append(z); del z
            del X0,X1; TU=None
            if s.T is not None: TU=s.T@U1; L+=U0.T@TU
            else: L+=U0.sum(0)[:,None]*U1.sum(0)
            E=s.J[r].float()+torch.log(L); E[I_,I_]=-60; E=expn(E); mu,nu=match(E); p=(E*mu*nu).clamp(max=1e9); p=p/(1+p); s.stat[r]=((p*p).sum().item(),(p[I_,s.su[r]].mean().item() if s.su is not None else 0))
            if s.keep: s.PR[r]=p.half()
            for d,(cav,k_,a_,U_) in enumerate(((nu,k1,a1,U1),(mu,k0,a0,U0))):   # d=0: message to a from its successor; d=1: message to b from its predecessor
                w=E*cav/L; w=w/w.sum(1,keepdim=True) if d==0 else (w/w.sum(0,keepdim=True)).T; w[w<1e-10]=0    # w[target,other]
                ab=w@a_; o=torch.empty(n)
                for a in range(0,N,256):
                    q=slice(R*a,min(R*a+256*R,n)); X=D['Lk'][q].float() if d==0 else D['Lk'][:,q].T.float(); o[q]=((X*k_).view(-1,N,R).sum(2)*w[ch[q]]).sum(1)
                Fx,gx,hx=(D['F2'],g2,h2) if d==0 else (D['F1'],g1,h1); m=torch.zeros(N,N)
                for t in range(R): o[t::R]+=(KX[d][t]*w).sum(1); KX[d][t]=None; m+=rp(Fx,t).T@mm(w.T*k_[t::R,None],rp(gx,t))
                NM[d][:,:R,r]=(o.view(N,R)+ab[:,None]); m=mm(m,hx)+ab
                if s.T is not None: m+=(s.T if d==0 else s.T.T)@(U_@w.T)
                else: m+=w@U_.sum(0)
                m=m.clamp_(1e-3,1e6).log_(); old=s.MU[d][r]; s.MU[d][r]=m.half() if old is None else (old.float()*s.damp+m*(1-s.damp)).half()
            del L,E,mu,nu,p,U0,U1,TU,m,w,ab,o
            
        for d in(0,1): s.M[d]=s.M[d]**s.damp*NM[d].clamp(min=1e-3,max=1e6)**(1-s.damp); 
        # evidence for identities
        G=s.lc+torch.log(s.M[0])+torch.log(s.M[1]); G[:,R]=0; Wu=torch.zeros(N,5)
        for q in range(120): it=P5[q]; r0=(it==R).nonzero()[0,0]; Wu[:,r0]+=sum(G[:,it[r],r] for r in range(5) if r!=r0).sub(G.amax(1).sum(1)).exp()
        Wu=Wu/Wu.sum(1,keepdim=True); S=sum(Wu[:,r]*(s.MU[0][r].float()+s.MU[1][r].float()).exp() for r in range(5)); s.logS=torch.log(S+1e-6); s.Wu=Wu; s.setw(); return s.logS
    keep=False; PR=[None]*5
