"""Real held-out proxy (repeat 4 of session s unknown): build the link pieces exactly as t3u.py (3 known repeats, clock), memory-light. import and call pieces(m,s)."""
import os,sys; os.environ.update(NET='l3s1',RHO='.6',PV='.1',CK='single',TS='.8,.9'); TBV=os.environ.get('TBV','0'); os.environ['TB']=TBV; CDV=float(os.environ.get('CD','0'))
os.chdir('/home/user/work/exp_link'); sys.path[:0]=['/home/user/work/exp_link','/home/user/work/swarm/f']; sys.argv=['full3.py','none']
import data as _d, numpy as _n
def _load(m,s,kind='train'):
    f={'train':f'train/{m}/session{s}.npz','t3':f'test/task3/{m}/session{s}.npz'}[kind]; d=_n.load(_d.O+f,allow_pickle=False); p=d['trial_ptr']; n=len(p)-1; tr=_n.repeat(_n.arange(n),_n.diff(p)); y=None
    if kind=='train': y=d['target']; o=_n.argsort(y,kind='stable'); iv=_n.empty(n,int); iv[o]=_n.arange(n); tr=iv[tr]; y=y[o]
    x=_n.zeros((n,_d.UN[m],251),_n.uint8); _n.add.at(x,(tr,d['unit_index'],d['spike_samples']//30+1),1); return x,y
def _cum(x):
    assert x.shape[-1]==251
    for a in range(0,len(x),1000): z=_n.cumsum(x[a:a+1000],-1,dtype=_n.int16); assert z.max()<256; x[a:a+1000]=z
    return x
_d.load,_d.cum=_load,_cum
src=open('t3u.py').read(); exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_num_threads(1); torch.set_flush_denormal(True)
from bpr import mv,mtv
TS={'mice1':.8,'mice2':.9}; N=2748; NT='l3s1'; RHO_=float(os.environ['RHO']); CD=CDV; q2=lambda M,Q:((M@Q)*M).sum(1); n4=4*N; I_=torch.arange(N)
st_=src.index("def state(c,mm)"); exec(src[st_:src.index("CD=float(")])
SG={('mice2',4):1,('mice1',2):1,('mice1',1):-1,('mice1',4):-1,('mice2',2):-1,('mice1',3):1,('mice2',1):1,('mice2',3):1}
def links_lean(c,mm):
    z=np.load(f'MA_{mm}.npz');w,iR,iS=z['w'],z['iR'],z['iS'];X,B=F(c,250,list(z['eh']),-1),F(c,0,list(z['ey']),1);X=(X-X.mean(0))/(X.std(0)+.05);B=(B-B.mean(0))/(B.std(0)+.05);n=len(X);Un=UN[mm];X,B,iR,iS=T(X),T(B),T(iR),T(iS);nh,ny=X.shape[1]//Un,B.shape[1]//Un
    ln=torch.nn.functional.linear;ge=torch.nn.functional.gelu;d=torch.load(f'{NT}_{mm}.pt');mlp=lambda p,x:ln(ge(ln(ge(ln(x,d[p+'.0.weight'],d[p+'.0.bias'])),d[p+'.3.weight'],d[p+'.3.bias'])),d[p+'.6.weight'],d[p+'.6.bias']);rt=lambda x,k:x.view(len(x),k,Un).mean(2)*3
    p=X@d['w'];u=mlp('f',torch.cat([X,rt(X,nh),p],1));v=mlp('g',torch.cat([B,rt(B,ny)],1));q=.5*(((B@iS)*B).sum(1)-((B@iR)*B).sum(1));pr=p@iR;h=.5*(pr*p).sum(1);Q=torch.empty(n,n)
    for a in range(0,n,1024): s_=slice(a,a+1024);Q[s_]=(d['a']*(pr[s_]@B.T-h[s_,None]+q)+u[s_,:-1]@v[:,:-1].T/4+v[:,-1])*TS[mm]
    i_=torch.arange(n);Q[i_,i_]=-40.
    for x_ in range(3):
        for y_ in range(3): Q[4*I_+x_,4*I_+y_]=-40.   # only the KNOWN repeats are masked by label
    r=torch.zeros(n)
    for _ in range(4):
        m_=torch.stack([(Q[a:a+1024]+r[a:a+1024,None]).logsumexp(0) for a in range(0,n,1024)]);k=m_.logsumexp(0);r=-torch.cat([(Q[a:a+1024]-k).logsumexp(1) for a in range(0,n,1024)])
    for a in range(0,n,1024): Q[a:a+1024]=(Q[a:a+1024]+r[a:a+1024,None]-k+np.log(n)).clamp(max=12)
    return Q
def pieces(m,s1):
    s=s1-1; k=(m,s1); c=load(*k)[0]; PI=np.random.default_rng(77).permutation(N); c[4*np.arange(N)+3]=c[4*PI+3].copy(); c=cum(c); t_=TS[m]; ie=torch.tensor([4*a+r for a in range(N) for r in range(3)]); l=links_lean(c,m); un=torch.arange(N)*4+3; E1=l[ie][:,un]; E2=l[un][:,ie].T.clone(); Tu=l[un][:,un].exp(); Tu[I_,I_]=0; Lk=torch.empty(3*N,3*N,dtype=torch.float16)
    for a in range(0,3*N,1024): Lk[a:a+1024]=l[ie[a:a+1024]][:,ie].half()
    del l
    kn,un,f,y,mf,my,xf,xy,H,iR,iS,ld=state(c,m); ch_=kn//4; ph=f@H; import pv3; torch.set_num_threads(1); PV=.1; _tl=torch.load; torch.load=lambda f,*a,**q:_tl(f.replace('PB_%s_1234'%m,'PB_%s_123'%m) if isinstance(f,str) else f,*a,**q); pp,wk,mu_,wu=pv3.pv3(c[(4*np.arange(N)[:,None]+np.arange(3)).flatten()],c[4*np.arange(N)+3],m,s1,PV,t_); pq=.5*(pp*pp).sum(1)[:,None]; import tl3; Gt,qt,Bt,pt=tl3.tl3(c,m,s1,float(TBV),True); del c
    a1=ph@iR; c1=-.5*q2(ph,iR)[:,None]; c2=-.5*q2(y,iR)+.5*q2(y,iS)+ld; w_=wk.T; tk=(Gt[ch_]*pt[kn]).sum(1)[:,None]
    for a in range(0,3*N,1024):
        q=slice(a,a+1024); h_=ch_[q]; Lk[q]=(Lk[q].float()+(a1[q]@y.T+c1[q]+c2)*t_+(pp[h_]@w_-pq[h_])+(Gt[h_]@Bt[kn].T-qt[h_][:,None])-tk[q]).clamp(max=11).exp().half()
    Lk.view(N,3,N,3)[I_,:,I_,:]=0
    add=(Gt@Bt[un].T-qt[:,None])[ch_]-tk; E1+=add; del add
    def quad(X_,M_,Q): return q2(X_,Q)[:,None]-2*(X_@Q)@M_.T+q2(M_,Q)[None]
    h=(t_*(-.5*quad(xy,my,iR-iS)+ld)).clamp(-20,20).exp(); F1=(E1+t_*(a1@xy.T+c1)+(pp@wu.T-pq)[ch_]).clamp_(-60,30).half(); g1=(-t_*(a1@my.T)-(pp@mu_.T)[ch_]).clamp_(-60,30).half(); HR=H@iR; a2=y@HR.T; h2=(t_*(-.5*quad(xf,mf,HR@H.T)+ld)).clamp(-20,20).exp(); w2=t_*(-.5*q2(y,iR)+.5*q2(y,iS)); F2=(E2+t_*(a2@xf.T)+w2[:,None]).clamp_(-60,30).half(); g2=(-t_*(a2@mf.T)+CD*(Bt[kn]@Gt.T-qt)).clamp_(-60,30).half(); h2=h2*(-CD*(pt[un]@Gt.T)).exp()
    for F_,g_ in((F1,g1),(F2,g2)):
        sh_=g_.float().max(1,keepdim=True)[0]; F_.copy_((F_.float()+sh_).clamp(max=60).half()); g_.copy_((g_.float()-sh_).half())
        F_[F_<-25]=-float('inf'); g_[g_<-30]=-float('inf')
    CLK=torch.tensor(np.load(f'clk3_{m}_{s1}.npy')).float().view(3*N,5,3).sum(2); CLK=CLK if SG[k]>0 else CLK.flip(1)
    return dict(PI=PI,log=1,R=3,Lk=Lk,F1=F1,g1=g1,h1=h,F2=F2,g2=g2,h2=h2,T=Tu,E1=E1.exp_().half(),E2=E2.exp_().half(),clk=CLK/CLK.sum(1,keepdim=True))
def links_half(c,mm):
    z=np.load(f'MA_{mm}.npz');w,iR,iS=z['w'],z['iR'],z['iS'];X,B=F(c,250,list(z['eh']),-1),F(c,0,list(z['ey']),1);X=(X-X.mean(0))/(X.std(0)+.05);B=(B-B.mean(0))/(B.std(0)+.05);n=len(X);Un=UN[mm];X,B,iR,iS=T(X),T(B),T(iR),T(iS);nh,ny=X.shape[1]//Un,B.shape[1]//Un
    ln=torch.nn.functional.linear;ge=torch.nn.functional.gelu;d=torch.load(f'{NT}_{mm}.pt');mlp=lambda p,x:ln(ge(ln(ge(ln(x,d[p+'.0.weight'],d[p+'.0.bias'])),d[p+'.3.weight'],d[p+'.3.bias'])),d[p+'.6.weight'],d[p+'.6.bias']);rt=lambda x,k:x.view(len(x),k,Un).mean(2)*3
    p=X@d['w'];u=mlp('f',torch.cat([X,rt(X,nh),p],1));v=mlp('g',torch.cat([B,rt(B,ny)],1));q=.5*(((B@iS)*B).sum(1)-((B@iR)*B).sum(1));pr=p@iR;h=.5*(pr*p).sum(1);Q=torch.empty(n,n,dtype=torch.float16)
    for a in range(0,n,1024): s_=slice(a,a+1024);Q[s_]=(d['a']*(pr[s_]@B.T-h[s_,None]+q)+u[s_,:-1]@v[:,:-1].T/4+v[:,-1])*TS[mm]
    i_=torch.arange(n);Q[i_,i_]=-40.; Q4=Q[:4*N,:4*N]; j_=torch.arange(4); Q[(4*I_[:,None,None]+j_[None,:,None]),(4*I_[:,None,None]+j_[None,None,:])]=-40.
    r=torch.zeros(n)
    for _ in range(4):
        m_=torch.stack([(Q[a:a+1024].float()+r[a:a+1024,None]).logsumexp(0) for a in range(0,n,1024)]);k=m_.logsumexp(0);r=-torch.cat([(Q[a:a+1024].float()-k).logsumexp(1) for a in range(0,n,1024)])
    for a in range(0,n,1024): Q[a:a+1024]=(Q[a:a+1024].float()+r[a:a+1024,None]-k+np.log(n)).clamp(max=12)
    return Q

def pieces4(m,s1):
    """REAL Task 3: 4 known repeats per character, unknown trials = test/task3 rows in file order (formulas of real10.py)"""
    k=(m,s1); t_=TS[m]; x=load(m,s1)[0]; c=np.zeros((5*N,)+x.shape[1:],np.uint8); c[:n4]=x; del x; c[n4:]=load(m,s1,'t3')[0]; cum(c); l=links_half(c,m); U=UN[m]; n=n4; ch_=torch.arange(n)//4; E1=l[:n4,n4:].float(); E2=l[n4:,:n4].float().T.clone(); Tu=l[n4:,n4:].float().exp(); Tu[I_,I_]=0; Lk=l[:n4,:n4].clone(); del l   # row order of the unknown trials is arbitrary; T diagonal = same trial
    E=[];MU=[];X3=[]
    for a,z in((0,40),(40,110),(180,250),(40,250)):
        x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32); xu=x[n4:]; x=x[:n4].reshape(N,4,U); mm_=x.mean(1); e=(x-(x.sum(1,keepdims=True)-x)/3).reshape(n4,U); sd=e.std(0); mu=e.mean(0); E.append(T((e-mu)/sd)); MU.append(T(mm_/sd)); X3.append(T(xu/sd))
    f=E[3]; B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f); y=f-E[0]@B; ys=y.std(0); y=y/ys; sh=lambda C:.8*C+.2*torch.diag(torch.diag(C)); Cx,Cy=sh(f.T@f/n),sh(y.T@y/n); C=(E[1].T@E[2]+E[2].T@E[1])/2/n; ev,V=torch.linalg.eigh(C); X=RHO_*(V*ev.clamp(min=0))@V.T
    H=torch.linalg.solve(Cx,X); R=Cy-X.T@H; iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); ld=.5*(torch.logdet(Cy)-torch.logdet(R)); mf,my,xf,xy=MU[3],(MU[3]-MU[0]@B)/ys,X3[3],(X3[3]-X3[0]@B)/ys; ph=f@H
    import pv3; torch.set_num_threads(1); pp,wk,mu_,wu=pv3.pv3(c[:n4],c[n4:],m,s1,.1,t_); del c; pq=.5*(pp*pp).sum(1)[:,None]; a1=ph@iR; c1=-.5*q2(ph,iR)[:,None]; c2=-.5*q2(y,iR)+.5*q2(y,iS)+ld
    for a in range(0,n,1024): q=slice(a,a+1024); h_=ch_[q]; Lk[q]=(Lk[q].float()+(a1[q]@y.T+c1[q]+c2)*t_+(pp[h_]@wk.T-pq[h_])).clamp(max=11).exp().half()
    Lk.view(N,4,N,4)[I_,:,I_,:]=0
    def quad(X_,M_,Q): return q2(X_,Q)[:,None]-2*(X_@Q)@M_.T+q2(M_,Q)[None]
    h=(t_*(-.5*quad(xy,my,iR-iS)+ld)).clamp(-20,20).exp(); F1=(E1+t_*(a1@xy.T+c1)+(pp@wu.T-pq)[ch_]).clamp_(-60,30).half(); g1=(-t_*(a1@my.T)-(pp@mu_.T)[ch_]).clamp_(-60,30).half(); HR=H@iR; a2=y@HR.T; h2=(t_*(-.5*quad(xf,mf,HR@H.T)+ld)).clamp(-20,20).exp(); w2=t_*(-.5*q2(y,iR)+.5*q2(y,iS)); F2=(E2+t_*(a2@xf.T)+w2[:,None]).clamp_(-60,30).half(); g2=(-t_*(a2@mf.T)).clamp_(-60,30).half()
    for F_,g_ in((F1,g1),(F2,g2)):
        sh_=g_.float().max(1,keepdim=True)[0]; F_.copy_((F_.float()+sh_).clamp(max=60).half()); g_.copy_((g_.float()-sh_).half()); F_[F_<-25]=-float('inf'); g_[g_<-30]=-float('inf')
    q=torch.tensor(np.load(f'clk1/clk_{m}_{s1}.npy')).float().view(n4,5,3).sum(2); q=q if SG[k]>0 else q.flip(1)
    return dict(log=1,R=4,Lk=Lk,F1=F1,g1=g1,h1=h,F2=F2,g2=g2,h2=h2,T=Tu,E1=E1.exp_().half(),E2=E2.exp_().half(),clk=q/q.sum(1,keepdim=True))
