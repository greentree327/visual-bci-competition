"""Joint inference: order p(a->b) <-> identities of unknown trials, all recordings. Modes: 'proxy MOUSE' (session 4 of MOUSE as Task 2; real Task-3 rows of the other recordings used through their posteriors) and 'real'."""
import sys,time,numpy as np,torch; mode=sys.argv[1]; pm=sys.argv[2] if mode=='proxy' else None; t0=time.time(); N=2748
if mode=='proxy': m=pm; sys.argv=['c2n.py',m]; exec(open('/home/user/work/exp_gaze/c2n.py').read().split("\nA={")[0]); V2={(m,4):[g,H,N2]}
else: sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
torch.set_num_threads(4); torch.set_flush_denormal(True); from data import *; T=lambda q:torch.tensor(np.asarray(q,np.float32)); sq=lambda c,a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32); TS=dict(zip(('mice1','mice2'),map(float,__import__('os').environ.get('TS','.8,.8').split(','))))
def F(c,t,e,sg): return np.concatenate([sq(c,min(t+sg*a,t+sg*b),max(t+sg*a,t+sg*b)) for a,b in zip(e[:-1],e[1:])],-1)
import os as _os

RHO=float(_os.environ.get('RHO','0')); SCR=int(_os.environ.get('SCR','0'))
def late(c,mm):
    """log LR that trial j (its activity 40-250 ms, what 0-40 ms explains removed, character/group mean of the other repeats removed) shares the state of trial i. Cross-covariance = RHO x the within-trial early/late covariance. First 4N rows only (groups of 4); zero elsewhere."""
    U=UN[mm]; n=4*N; W=((0,40),(40,110),(180,250),(40,250)); E=[]
    for a,z in W:
        x=np.sqrt(c[:n][...,z]-c[:n][...,a]+.375).astype(np.float32).reshape(N,4,U); e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U)); E.append((e-e.mean(0))/e.std(0))
    f=E[3]; B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f); y=f-E[0]@B; y=y/y.std(0); sh=lambda C:.8*C+.2*torch.diag(torch.diag(C)); Cx,Cy=sh(f.T@f/n),sh(y.T@y/n); C=(E[1].T@E[2]+E[2].T@E[1])/2/n; ev,V=torch.linalg.eigh(C); X=RHO*(V*ev.clamp(min=0))@V.T
    H=torch.linalg.solve(Cx,X); p=f@H; R=Cy-X.T@H; iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); ld=.5*(torch.logdet(Cy)-torch.logdet(R)); 
    if SCR: q=torch.randperm(n,generator=torch.Generator().manual_seed(int(c[:200].sum())%100003)); y=y[q]
    Z=(p@iR)@y.T-.5*((p@iR)*p).sum(1)[:,None]-.5*((y@iR)*y).sum(1)+.5*((y@iS)*y).sum(1)+ld; print('    late term',mm,'sd over pairs %.2f'%Z[:500].std().item(),flush=True); return Z
_mode=mode; PV=float(_os.environ.get('PV','0')); MEANS={}; CUR=None
def prevterm(c,mm):   # effect of the previous character on the response 40-110 ms; character mean from the other sessions when known (CUR), else from the group itself
    import fitb; m_=_mode; o=torch.load(f"PB_{mm}_{'123' if (m_=='proxy' and mm==pm) else '1234'}.pt"); e0,Y,M=fitb.parts(c); tr=[1,2,3] if (m_=='proxy' and mm==pm) else [1,2,3,4]
    if CUR is not None and CUR[0]==mm and CUR[1] in tr:
        for s_ in tr:
            if (mm,s_) not in MEANS: MEANS[mm,s_]=fitb.parts(cum(load(mm,s_)[0]))[2]
        M=sum(MEANS[mm,s_] for s_ in tr if s_!=CUR[1])/(len(tr)-1)
    f=M@o['V']; f=(f-f.mean(0))/f.std(0); Z=0
    for (B0,L,Bh),y in zip(o['win'],Y): w=torch.linalg.solve_triangular(L,(y-e0@B0).T,upper=False).T; p=PV*(f@Bh); Z=Z+p@w.T-.5*(p*p).sum(1)[:,None]
    return Z.repeat_interleave(4,0)
TA=float(_os.environ.get('TA','0')); TB=float(_os.environ.get('TB','0')); TXF=float(_os.environ.get('TXF','.5')); MT={}
def tailterm(X,B,mm):   # clean mean response of the previous character (other sessions) predicts the first 40 ms of the next trial; rows = first 4N trials (groups of 4), columns = every trial
    tr=[1,2,3] if (_mode=='proxy' and mm==pm) else [1,2,3,4]; o=torch.load(f"TL_{mm}_{''.join(map(str,tr))}.pt"); n4_=4*N; sc=TXF
    if CUR is not None and CUR[0]==mm and CUR[1] in tr:
        for s_ in tr:
            if (mm,s_) not in MT: a=F(cum(load(mm,s_)[0]),250,list(np.load(f'MA_{mm}.npz')['eh']),-1); MT[mm,s_]=T((a-a.mean(0))/(a.std(0)+.05)).view(N,4,-1).mean(1)
        M=sum(MT[mm,s_] for s_ in tr if s_!=CUR[1])/(len(tr)-1); sc=1.
    else: M=X[:n4_].view(N,4,-1).mean(1)
    if sc==0: return 0.
    M=M-M.mean(0); f=M@o['V'][:,:40]; f=f/f.std(0); d=sc*(TA*(X[:n4_]@o['dX']+(M@o['V']@o['dM']).repeat_interleave(4,0))+TB*(f@o['Bm']).repeat_interleave(4,0)); g=d@o['iR']; return g@B.T-(g*(X[:n4_]@o['w'])).sum(1)[:,None]-.5*(g*d).sum(1)[:,None]
DB=int(_os.environ.get('DB','0'))
def deown(B,c,mm):   # remove from the first 40 ms what the character's OWN visual response explains (own-response PCs of the group mean, ridge)
    U=UN[mm]; n4_=4*N; b=B[:n4_].view(N,4,-1).mean(1); f=lambda a,z:np.sqrt(c[:n4_][...,z]-c[:n4_][...,a]+.375).astype(np.float32).reshape(N,4,U).mean(1); x=T(np.concatenate([f(40,60),f(60,90),f(90,130),f(130,250)],1)); x=(x-x.mean(0))/(x.std(0)+1e-3); _,_,vt=torch.linalg.svd(x,full_matrices=False); x=x@vt[:DB].T; x=x/x.std(0)
    W=torch.linalg.solve(x.T@x+30*torch.eye(DB),x.T@(b-b.mean(0))); p=x@W; q=torch.randperm(N,generator=torch.Generator().manual_seed(3)); Wq=torch.linalg.solve(x.T@x+30*torch.eye(DB),x[q].T@(b-b.mean(0))); print('    own response explains %.4f of the group-mean variance of 0-40 ms (shuffled %.4f)'%((p**2).sum()/((b-b.mean(0))**2).sum(),((x[q]@Wq)**2).sum()/((b-b.mean(0))**2).sum()),flush=True)
    B=B.clone(); B[:n4_]-=p.repeat_interleave(4,0); return B
TCS=float(_os.environ.get('TCS','0'))
def links(c,mm,NET=None):
    z=np.load(f'MA_{mm}.npz'); w,iR,iS=z['w'],z['iR'],z['iS']; X,B=F(c,250,list(z['eh']),-1),F(c,0,list(z['ey']),1); X=(X-X.mean(0))/(X.std(0)+.05); B=(B-B.mean(0))/(B.std(0)+.05); n=len(X); Un=UN[mm]
    if NET:
        X,B,iR,iS=T(X),T(B),T(iR),T(iS); B=deown(B,c,mm) if DB>0 else B; nh,ny=X.shape[1]//Un,B.shape[1]//Un; ln=torch.nn.functional.linear; ge=torch.nn.functional.gelu; mlp=lambda p,x:ln(ge(ln(ge(ln(x,d[p+'.0.weight'],d[p+'.0.bias'])),d[p+'.3.weight'],d[p+'.3.bias'])),d[p+'.6.weight'],d[p+'.6.bias']); rt=lambda x,k:x.view(len(x),k,Un).mean(2)*3
        Q=0; L_=NET.split(',')
        for f_ in L_: d=torch.load(f'{f_}_{mm}.pt'); p=X@d['w']; u=mlp('f',torch.cat([X,rt(X,nh),p],1)); v=mlp('g',torch.cat([B,rt(B,ny)],1)); q=.5*(((B@iS)*B).sum(1)-((B@iR)*B).sum(1)); Q=Q+(d['a']*((p@iR)@B.T-.5*((p@iR)*p).sum(1)[:,None]+q)+u[:,:-1]@v[:,:-1].T/4+v[:,-1])*(TS[mm]/len(L_))
    else: p=X@w; Q=(T(p@iR)@T(B).T+T(-.5*((p@iR)*p).sum(1))[:,None]+T(-.5*((B@iR)*B).sum(1)+.5*((B@iS)*B).sum(1)))*TS[mm]
    if NET and TCS>0:
        o_=torch.load(f"TC_{mm}_{'123' if (_mode=='proxy' and mm==pm) else '1234'}.pt"); d_=TCS*(X@o_['M']); g_=d_@o_['iR']; Q=Q+g_@B.T-(g_*(X@o_['w'])).sum(1)[:,None]-.5*(g_*d_).sum(1)[:,None]
    if NET and (TA>0 or TB>0): Q[:4*N]+=tailterm(X,B,mm)
    if RHO>0: Q[:4*N,:4*N]+=late(c,mm)*TS[mm]
    if PV>0: Q[:4*N,:4*N]+=prevterm(c,mm)*TS[mm]/.8
    if _os.environ.get('MASK','1')=='1':   # a trial never follows itself, nor another repeat of its own character
        i_=torch.arange(n); Q[i_,i_]=-40.; o_=torch.arange(4); b_=torch.arange(min(n//4,N)); Q[(4*b_[:,None,None]+o_[None,:,None]),(4*b_[:,None,None]+o_[None,None,:])]=-40.
    r=torch.zeros(n)
    for _ in range(4): k=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-k,1)
    return (Q+r[:,None]-k+np.log(n)).clamp(max=12).to(torch.float16)
KS=[(a,b_) for a in('mice1','mice2') for b_ in(1,2,3,4)]; K=[k for k in KS if not(mode=='proxy' and k==(pm,4))]; X2=[(pm,4)] if mode=='proxy' else [('mice1',5),('mice2',5)]; PT={k:torch.tensor(np.load(f'/home/user/work/exp_ord2/PT3_{k[0]}_{k[1]-1}.npy').astype(np.float32)) for k in K}
def G4(l): return torch.stack([l[4*a:4*a+4].float().exp().sum(0) for a in range(N)])
g4=lambda M:M[:,:4*N].reshape(N,N,4).sum(2)
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p
I_=torch.arange(N); n4=4*N; pri=np.log(5/N); gs=lambda l:l.view(N,4,N,4).sum((1,3)); c0_=lambda t:t-t.max(1,keepdim=True)[0]; CK=_os.environ.get('CK','single')
SG={('mice2',4):1,('mice1',2):1,('mice1',1):-1,('mice1',4):-1,('mice2',2):-1,('mice1',3):1,('mice2',1):1,('mice2',3):1}
SG5={}
def ckq(k):
    if CK=='none': return torch.full((n4,5),.2)
    if CK=='joint' and k in K: w=torch.tensor(np.load(_os.environ['JF'])[f'g_{k[0]}_{k[1]}']).view(n4,5,3).sum(2).clamp(min=1e-6)**.5; return w/w.sum(1,keepdim=True)
    q=torch.tensor(np.load(f'clk1/clk_{k[0]}_{k[1]}.npy')).float().view(n4,5,3).sum(2); return q if (SG.get(k) or SG5[k])>0 else q.flip(1)
def bal(l,w):
    v=torch.ones(n4); W=w.sum()
    for _ in range(4): u=W/(l@(w*v)).clamp(min=1e-3); v=W/(l.T@(w*u)).clamp(min=1e-3)
    return u,v
def prep(k):   # -> per-round evidence (5,N,N) from the known repeats, and the round-free Task-3 part
    global CUR; CUR=k; c=cum(np.concatenate([load(*k)[0],load(*k,'t3')[0]])); l=links(c,k[0],NT); CUR=None; l=l.float().exp_(); q=PT[k]; t=l[n4:,n4:].clone(); t[I_,I_]=0; T3=.04*(l[:n4,n4:].view(N,4,N).sum(1)@q+(l[n4:,:n4].view(N,N,4).sum(2).T@q).T+q.T@t@q); lk=l[:n4,:n4].clone(); del l,t; Q=ckq(k); m=Q.view(N,4,5).sum(1).clamp(max=1); e=[]
    for r in range(5): w=Q[:,r]; u,v=bal(lk,w); ms=(1-m[:,r][:,None]*m[:,r]).clamp(min=0) if CK!='none' else .36; e.append(ms*(T3/.36 if U3 else 1.)+gs((lk*(w*u)[:,None])*(w*v)))   # an unseen repeat is a Task-3 trial
    return torch.log(torch.stack(e)+1e-3).to(torch.float16)
def readout(lk,Q,q,R):   # test groups: R[r][a,c] = probability that a precedes c in round r
    o=[]
    for fwd in(1,0):
        L=lk if fwd else lk.T; X=[torch.zeros(N,N) for _ in range(4)]
        for r in range(5):
            w=Q[:,r]; u,v=bal(L,w); Rr=R[r] if fwd else R[r].T
            Z=((L*(w*u)[:,None]).view(N,4,n4).sum(1))*v; Z=Z.view(N,N,4); Z[I_,I_]=0
            for j in range(4): X[j]+=w[j::4][:,None]*(.2+(Z[:,:,j].T@q)@Rr)
        o.append(sum(torch.log(x+1e-3) for x in X))
    return o
def order(J): S=torch.logsumexp(J,0)-np.log(5); p=norm(torch.sigmoid(S+pri)).clamp(max=1); return p,p*torch.softmax(J,0)
NT=_os.environ.get('NET'); U3=int(_os.environ.get('U3','1'))
c0_=lambda t:t-t.max(1,keepdim=True)[0]
def sink(C): P=torch.tensor(np.asarray(DC.sinkhorn_posterior(C.numpy().astype(np.float32),T=1.0)),dtype=torch.float32); return P/P.sum(1,keepdim=True)
if mode=='real':
    sys.path.insert(0,'/home/user/work/exp_t3'); from decide import build_utility; from scipy.optimize import linear_sum_assignment
    GI=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; Ut=build_utility(GI,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(Ut,100); cc_=lambda L:L-L.max(1,keepdims=True); GK={'mice1':'g1.5s','mice2':'g1'}; WB={'mice1':(.4379,.1332,.3654),'mice2':(.4868,.1934,.2443)}; W2={'mice1':((1.3,.97),(1.24,.92),(1.18,.91)),'mice2':((1.18,.93),(1.11,.78),(1.0,.68))}
    def crisp(P): r,c=linear_sum_assignment(-(P.numpy()@Ut.T).astype(np.float64)); o=np.empty(N,int); o[r]=c; return o
    B2={}
    for mm in('mice1','mice2'):
        w=WB[mm]; B2[mm]=T(w[0]*cc_(np.load(f'/home/user/work/exp_gaze/P_{mm}_4.npz')[GK[mm]].astype(np.float32))+w[1]*cc_(np.asarray(np.load(f'/home/user/work/exp_dec/dl/t2final/H5_{mm}.npy',allow_pickle=False)[0]))+w[2]*cc_(np.load(f'/home/user/work/exp_nc/dl/N_real_{mm}.npz',allow_pickle=False)['T2_gaze'].astype(np.float32)))
    P2={(mm,5):sink(B2[mm]) for mm in B2}; Q0={k:v.clone() for k,v in P2.items()}; J=0
    for k in K: J=J+prep(k).float(); print('  ',k,f'{time.time()-t0:.0f}s',flush=True)
    J[:,I_,I_]=-9; LT={k:links(cum(load(*k,'t2')[0]),k[0],NT) for k in X2}
    ent=lambda P:(P*P.clamp(min=1e-12).log()).sum(1).mean().item()
    def five(k): a=torch.log(.36+.04*(P2[k].T@gs(LT[k].float().exp_())@P2[k])); a[I_,I_]=0; return a
    for it in range(3):
        A5={k:five(k) for k in X2}; new={}
        for k in X2:
            o5=[x for x in X2 if x!=k][0]; p,R=order(J+A5[o5]); lk=LT[k].float().exp_(); res={}
            for sg in((1,-1) if it==0 else (SG5[k],)):
                SG5[k]=sg; x,y=readout(lk,ckq(k),P2[k],R); w=W2[k[0]][it]; C=B2[k[0]]+w[0]*c0_(x)+w[1]*c0_(y); res[sg]=(torch.logsumexp(C-0,1).mean().item(),(P2[k]*(x+y)).sum(1).mean().item(),sink(C))
            g=max(res,key=lambda q:res[q][1]); SG5[k]=g; new[k]=res[g][2]; print(k,'round',it+1,'clock direction',g,'order score at the current answers',{a:round(v[1],3) for a,v in res.items()},'mean max posterior %.3f -> %.3f'%(P2[k].max(1)[0].mean(),new[k].max(1)[0].mean()),f'{time.time()-t0:.0f}s',flush=True); del lk
        P2=new
    J[:,I_,I_]=-9; del LT
    def save(k,v,old,tag): o=crisp(v); o0=crisp(old); z=np.load(tag); eo=lambda a:(v.numpy()*Ut[a]).sum(1).mean(); print(k,'mean max posterior %.3f | changed vs v9 %.3f, vs v14 %.3f | expected OCF: v9 answers %.2f, v14 answers %.2f, new %.2f'%(v.max(1)[0].mean(),(o!=o0).mean(),(o!=z['crisp']).mean(),eo(o0),eo(z['crisp']),eo(o)),flush=True); np.savez(f'real17_{k[0]}_{k[1]}.npz',P=v.numpy().astype(np.float32),crisp=o)
    for k in X2: save(k,P2[k],Q0[k],f'real16_{k[0]}_5.npz')
    RHO_=RHO; W3={'mice1':(1.05,.86),'mice2':(1.03,.86)}
    def state(c,mm):   # 4 known repeats, Task-3 rows unknown (raw, character removed per candidate)
        U=UN[mm]; W=((0,40),(40,110),(180,250),(40,250)); kn=torch.arange(4*N); un=torch.arange(4*N,5*N); E=[];MU=[];X3=[]
        for a,z in W:
            x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32); xu=x[4*N:]; x=x[:4*N].reshape(N,4,U); m=x.mean(1); e=(x-(x.sum(1,keepdims=True)-x)/3).reshape(4*N,U); sd=e.std(0); mu=e.mean(0); E.append(T((e-mu)/sd)); MU.append(T(m/sd)); X3.append(T(xu/sd))
        n=4*N; f=E[3]; B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f); y=f-E[0]@B; ys=y.std(0); y=y/ys; sh=lambda C:.8*C+.2*torch.diag(torch.diag(C)); Cx,Cy=sh(f.T@f/n),sh(y.T@y/n); C=(E[1].T@E[2]+E[2].T@E[1])/2/n; ev,V=torch.linalg.eigh(C); X=RHO_*(V*ev.clamp(min=0))@V.T
        H=torch.linalg.solve(Cx,X); R=Cy-X.T@H; iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); ld=.5*(torch.logdet(Cy)-torch.logdet(R)); return kn,un,f,y,MU[3],(MU[3]-MU[0]@B)/ys,X3[3],(X3[3]-X3[0]@B)/ys,H,iR,iS,ld
    q2=lambda M,Q:((M@Q)*M).sum(1)

    p,R=order(J); del p,J
    for k in K:
        m_=k[0]; c=cum(np.concatenate([load(*k)[0],load(*k,'t3')[0]])); RHO=0.; PVS=PV; PV=0.; TBS=TB; TB=0.; l=links(c,m_,NT); RHO=RHO_; PV=PVS; TB=TBS; import tl3; Gt,qt,Bt,pt=tl3.tl3(c,m_,k[1],TB,False); kn,un,f,y,mf,my,xf,xy,H,iR,iS,ld=state(c,m_); t_=TS[m_]; ph=f@H; ch=kn//4; import pv3; pp,wk,mu_,wu=pv3.pv3(c[:n4],c[n4:],m_,k[1],PV,TS[m_]); pq=.5*(pp*pp).sum(1)[:,None]
        Lk=(l[kn][:,kn].float()+((ph@iR)@y.T-.5*q2(ph,iR)[:,None]-.5*q2(y,iR)+.5*q2(y,iS)+ld)*t_+(pp@wk.T-pq)[ch]+(Gt@Bt[kn].T-qt[:,None])[ch]-(Gt[ch]*pt[kn]).sum(1)[:,None]).clamp(max=12).exp(); E1=l[kn][:,un].float()+(Gt@Bt[un].T-qt[:,None])[ch]-(Gt[ch]*pt[kn]).sum(1)[:,None]; E2=l[un][:,kn].float().T; tt=l[un][:,un].float().exp(); tt[I_,I_]=0; del l
        quad=lambda X_,M_,Q:q2(X_,Q)[:,None]-2*(X_@Q)@M_.T+q2(M_,Q)[None]
        a1=ph@iR; h1=(t_*(-.5*quad(xy,my,iR-iS)+ld)).clamp(-20,20).exp(); F1=(E1+t_*(a1@xy.T-.5*q2(ph,iR)[:,None])+(pp@wu.T-pq)[ch]).clamp(max=30).exp(); g1=(-t_*(a1@my.T)-(pp@mu_.T)[ch]).clamp(max=30).exp(); HR=H@iR; a2=y@HR.T; h2=(t_*(-.5*quad(xf,mf,HR@H.T)+ld)).clamp(-20,20).exp(); w2=t_*(-.5*q2(y,iR)+.5*q2(y,iS)); F2=(E2+t_*(a2@xf.T)+w2[:,None]).clamp(max=30).exp(); g2=(-t_*(a2@mf.T)).clamp(max=30).exp()
        Q=ckq(k); mc=(1-Q.view(N,4,5).sum(1)).clamp(min=.01); mc=mc/mc.sum(1,keepdim=True); A_=0;B_=0; q_=PT[k]
        for r_ in range(5):
            w=Q[:,r_]; u,v=bal(Lk,w); W=w.sum(); x1=W/(E1.exp().T@(w*u)).clamp(min=1e-3); x2=W/(E2.exp().T@(w*v)).clamp(min=1e-3); Rr=R[r_]
            miss1=5*((q_*mc[:,r_]).T@tt).T@Rr/5; miss2=5*((q_*mc[:,r_]).T@tt.T).T@Rr.T/5       # neighbour is itself a Task-3 trial (its character's missing round is this one)
            A_=A_+mc[:,r_]*(1e-3+miss1+h1*((F1*(w*u)[:,None]*x1).T@(Rr[ch]*g1))); B_=B_+mc[:,r_]*(1e-3+miss2+h2*((F2*(w*v)[:,None]*x2).T@(Rr.T[ch]*g2)))
        np.savez(f'/dev/shm/t1c/t3ord_{k[0]}_{k[1]}.npz',A=torch.log(A_).numpy().astype(np.float32),B=torch.log(B_).numpy().astype(np.float32)); print(k,'order terms saved',f'{time.time()-t0:.0f}s',flush=True)
