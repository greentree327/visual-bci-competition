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
def links(c,mm,NET=None):
    z=np.load(f'MA_{mm}.npz'); w,iR,iS=z['w'],z['iR'],z['iS']; X,B=F(c,250,list(z['eh']),-1),F(c,0,list(z['ey']),1); X=(X-X.mean(0))/(X.std(0)+.05); B=(B-B.mean(0))/(B.std(0)+.05); n=len(X); Un=UN[mm]
    if NET:
        X,B,iR,iS=T(X),T(B),T(iR),T(iS); nh,ny=X.shape[1]//Un,B.shape[1]//Un; ln=torch.nn.functional.linear; ge=torch.nn.functional.gelu; mlp=lambda p,x:ln(ge(ln(ge(ln(x,d[p+'.0.weight'],d[p+'.0.bias'])),d[p+'.3.weight'],d[p+'.3.bias'])),d[p+'.6.weight'],d[p+'.6.bias']); rt=lambda x,k:x.view(len(x),k,Un).mean(2)*3
        Q=0; L_=NET.split(',')
        for f_ in L_: d=torch.load(f'{f_}_{mm}.pt'); p=X@d['w']; u=mlp('f',torch.cat([X,rt(X,nh),p],1)); v=mlp('g',torch.cat([B,rt(B,ny)],1)); q=.5*(((B@iS)*B).sum(1)-((B@iR)*B).sum(1)); Q=Q+(d['a']*((p@iR)@B.T-.5*((p@iR)*p).sum(1)[:,None]+q)+u[:,:-1]@v[:,:-1].T/4+v[:,-1])*(TS[mm]/len(L_))
    else: p=X@w; Q=(T(p@iR)@T(B).T+T(-.5*((p@iR)*p).sum(1))[:,None]+T(-.5*((B@iR)*B).sum(1)+.5*((B@iS)*B).sum(1)))*TS[mm]
    if RHO>0: Q[:4*N,:4*N]+=late(c,mm)*TS[mm]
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
def ckq(k):
    if CK=='none': return torch.full((n4,5),.2)
    if CK=='joint' and k in K: w=torch.tensor(np.load(_os.environ['JF'])[f'g_{k[0]}_{k[1]}']).view(n4,5,3).sum(2).clamp(min=1e-6)**.5; return w/w.sum(1,keepdim=True)
    q=torch.tensor(np.load(f'clk1/clk_{k[0]}_{k[1]}.npy')).float().view(n4,5,3).sum(2); return q if SG[k]>0 else q.flip(1)
def bal(l,w):
    v=torch.ones(n4); W=w.sum()
    for _ in range(4): u=W/(l@(w*v)).clamp(min=1e-3); v=W/(l.T@(w*u)).clamp(min=1e-3)
    return u,v
import itertools; PM_=torch.tensor(list(itertools.permutations(range(5),4)))
def load_links(k):
    c=cum(np.concatenate([load(*k)[0],load(*k,'t3')[0]])); l=links(c,k[0],NT).float().exp_(); q=PT[k]; t=l[n4:,n4:].clone(); t[I_,I_]=0; T3=.04*(l[:n4,n4:].view(N,4,N).sum(1)@q+(l[n4:,:n4].view(N,N,4).sum(2).T@q).T+q.T@t@q); return l[:n4,:n4].log().to(torch.float16),T3.to(torch.float32)
def perm_post(lp):   # lp: 4N x 5 log weights -> posterior that the 4 repeats sit in 4 different rounds
    a=lp.view(N,4,5); s_=sum(a[:,k][:,PM_[:,k]] for k in range(4)); w=torch.softmax(s_,1); o=torch.zeros(N,4,5)
    for k in range(4):
        for r in range(5): o[:,k,r]=w[:,PM_[:,k]==r].sum(1)
    return o.view(n4,5)
def evid(lk,Q,T3):
    m=Q.view(N,4,5).sum(1).clamp(max=1); e=[]
    for r in range(5): w=Q[:,r]; u,v=bal(lk,w); e.append((1-m[:,r][:,None]*m[:,r]).clamp(min=0)*(T3/.36)+gs((lk*(w*u)[:,None])*(w*v)))
    return torch.log(torch.stack(e)+1e-3).to(torch.float16)
def messages(lk,Q,R):   # evidence of every trial for round r from its neighbours, order from the other recordings
    M=torch.zeros(n4,5)
    for r in range(5):
        w=Q[:,r]; u,v=bal(lk,w); m=w.view(N,4).sum(1).clamp(max=1)
        Z=((lk*(w*u)[:,None]).view(N,4,n4).sum(1))*v; Z+=(1-m)[:,None]; M[:,r]+=torch.log((Z*R[r].repeat_interleave(4,1)).sum(0)+(1-R[r].sum(0)).clamp(min=0).repeat_interleave(4)+.02)
        Z=((lk*(w*v)).view(n4,N,4).sum(2))*u[:,None]; Z+=(1-m); M[:,r]+=torch.log((Z*R[r].repeat_interleave(4,0)).sum(1)+(1-R[r].sum(1)).clamp(min=0).repeat_interleave(4)+.02)
    return M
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
if mode=='proxy':
    b=None; k2=(m,4)
    def rep(lab,ms):
        global b
        C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
        print(m,f'{lab:36s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],f'{time.time()-t0:.0f}s',flush=True); return C
    C0=rep('v9 blend',V2[k2]); q=sink(C0)
    LL={k:load_links(k) for k in K}; q0={k:ckq(k) for k in K}; Qk=dict(q0); E={k:evid(LL[k][0].float().exp(),Qk[k],LL[k][1]) for k in K}; lt=links(cum(load(*k2)[0]),m,NT).float().exp_(); qt0=ckq(k2); Qt=qt0; ET=float(_os.environ.get('ETA','1')); qi=q; print('loaded',f'{time.time()-t0:.0f}s',flush=True)
    for it in range(int(_os.environ.get('IT','4'))+1):
        J=sum(e.float() for e in E.values()); J[:,I_,I_]=-9; p,R=order(J); x,y=readout(lt,Qt,qi,R); C=rep(f'loop {it}',V2[k2]+[c0(x),c0(y)]); print('     links >.5/.9/.99',[(p>t).sum().item() for t in(.5,.9,.99)],'sum p^2 %.0f'%(p*p).sum().item(),'round certainty',[round(v.max(1)[0].mean().item(),2) for v in Qk.values()],'test %.2f'%Qt.max(1)[0].mean().item(),flush=True)
        if it==int(_os.environ.get('IT','4')): break
        new={}
        for k in K: Jx=J-E[k].float(); Jx[:,I_,I_]=-9; _,Rx=order(Jx); lk=LL[k][0].float().exp(); M=messages(lk,Qk[k],Rx); new[k]=perm_post(torch.log(q0[k].clamp(min=1e-4))+ET*M); E[k]=evid(lk,new[k],LL[k][1])
        Qk=new; qi=sink(C)
        # test groups: neighbours in terms of groups through the identity posterior
        if int(_os.environ.get('TQ','1')): RG=torch.stack([qi@R[r]@qi.T for r in range(5)]); RG[:,I_,I_]=0; Qt=perm_post(torch.log(qt0.clamp(min=1e-4))+ET*messages(lt,Qt,RG)); del RG
    np.savez(f'loop_{m}.npz',C=C.numpy(),**{f'q_{k[0]}_{k[1]}':v.numpy() for k,v in Qk.items()})
