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
    r=torch.zeros(n)
    for _ in range(4): k=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-k,1)
    return (Q+r[:,None]-k+np.log(n)).clamp(max=12).to(torch.float16)
KS=[(a,b_) for a in('mice1','mice2') for b_ in(1,2,3,4)]; K=[k for k in KS if not(mode=='proxy' and k==(pm,4))]; X2=[(pm,4)] if mode=='proxy' else [('mice1',5),('mice2',5)]; PT={k:torch.tensor(np.load(f'/home/user/work/exp_ord2/PT3_{k[0]}_{k[1]-1}.npy').astype(np.float32)) for k in K}
def G4(l): return torch.stack([l[4*a:4*a+4].float().exp().sum(0) for a in range(N)])
g4=lambda M:M[:,:4*N].reshape(N,N,4).sum(2)
# two sets of links: "O" estimates the order (OM = lin | net | mix), "E" reads out identities given the order (network when NET is given)
NT=_os.environ.get('NET'); OM=_os.environ.get('OM','lin' if NT else 'lin'); FF={};BB={};base={};TT={};FFo={};BBo={};TTo={}
LL={}; ST={}
from bp2 import states,chainbp2
for k in K+X2:
    c=cum(np.concatenate([load(*k)[0],load(*k,'t3')[0]]) if k in K else load(*k,'train' if k[1]==4 else 't2')[0]); l=links(c,k[0],NT)
    o=l if (OM=='net' or not NT) else links(c,k[0]); o=((o.float()+l.float())/2).to(torch.float16) if OM=='mix' and NT else o
    FF[k]=G4(l[:4*N]); BB[k]=G4(l[:,:4*N].T); f_=G4(o[:4*N]); b_=G4(o[:,:4*N].T); base[k]=g4(f_)
    if k in K: TT[k]=l[4*N:,4*N:].float().exp(); TTo[k]=o[4*N:,4*N:].float().exp(); FFo[k]=f_[:,4*N:].clone(); BBo[k]=b_[:,4*N:].clone(); FF[k]=torch.cat([torch.zeros(N,0),FF[k][:,4*N:]],1).clone(); BB[k]=BB[k][:,4*N:].clone()
    if k in K: LL[k]=o[:4*N,:4*N].clone(); ST[k]=states(c,UN[k[0]])
    del l,o,f_,b_; print('  ',k,f'{time.time()-t0:.0f}s',flush=True)
print('links and groups ready',f'{time.time()-t0:.0f}s',flush=True); pri=np.log(5/N)
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p
def terms(PT,P2,use3=True,use2=True):
    A={};own={}
    for k in K:
        own[k]=torch.log(.36+.04*base[k])
        if use3: q=PT[k]; A[k]=torch.log(.04*(base[k]+FFo[k]@q+(BBo[k]@q).T+q.T@TTo[k]@q)+1e-3)
        else: A[k]=own[k]
    if use2:
        for k in X2: q=P2[k]; A[k]=torch.log(.36+.04*(q.T@base[k]@q))
    return A,own
I_=torch.arange(N)
def ev3(k,p,PT):  # Task-3 rows of recording k
    q=PT[k]; t=TT[k].clone(); t[I_,I_]=0; Fx=.2*FF[k]+.2*(q.T@t); Bx=.2*BB[k]+.2*(q.T@t.T); return torch.log(1e-3+Fx.T@(p/5)),torch.log(1e-3+Bx.T@(p.T/5))
def ev2(k,p,q):
    o=[]
    for M,pp in((FF[k],p/5),(BB[k],p.T/5)):
        X=torch.zeros(N,N)
        for j in range(4): Z=.2*M[:,j::4]; Z=Z.clone(); Z[I_,I_]=0; X+=torch.log(.2+(Z.T@q)@pp)
        o.append(X)
    return o
c0_=lambda t:t-t.max(1,keepdim=True)[0]
def sink(C): P=torch.tensor(np.asarray(DC.sinkhorn_posterior(C.numpy().astype(np.float32),T=1.0)),dtype=torch.float32); return P/P.sum(1,keepdim=True)
W3={'mice1':(.9,.57),'mice2':(1.1,.63)}
if mode=='proxy':
    b=None; k2=(m,4)
    def rep(lab,ms):
        global b
        C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
        print(m,f'{lab:36s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],f'{time.time()-t0:.0f}s',flush=True); return C
    C0=rep('v9 blend',V2[k2]); q=sink(C0)
    from bp import chainbp
    A,own=terms(PT,None,True,False); S=sum(A.values())
    def go(lab,S_): p=norm(torch.sigmoid(S_+pri)); x,y=ev2(k2,p,q); return rep(lab,V2[k2]+[c0(x),c0(y)])
    Lk=[LL[k] for k in K]; Sk=[ST[k] for k in K]; print('state axes',ST[K[0]][2][:6],ST[K[-1]][2][:6]); go('pairs',S); g=torch.Generator().manual_seed(0); sc=0; Lq=[]; Sq=[]
    AT=torch.log(.36+.04*base[k2]); AT.fill_diagonal_(0); eT=AT.exp(); qp=torch.randperm(N,generator=torch.Generator().manual_seed(3)); eS=eT[qp][:,qp]
    def qual(it,R,full=False):
        P=norm(torch.sigmoid(R+pri)).clamp(max=.999); h=torch.log(1-P+P*eT).sum().item(); hs=torch.log(1-P+P*eS).sum().item(); o=''
        for lo,hi in((.5,.9),(.9,.99),(.99,1.1)): m_=(P>lo)&(P<=hi); o+=f' p {lo}-{hi}: n {m_.sum().item()}, held-out evidence {AT[m_].mean().item():+.3f}'
        print(f'      it {it}: held-out recording log-likelihood {h:+.1f} (scrambled {hs:+.1f}) |{o}',flush=True)
    qual('pairs',S); import os; R=chainbp2(S,Lk,Sk,rho=float(os.environ.get('R0','.7')),phi=float(os.environ.get('PH','.9')),iters=int(os.environ.get('IT','16')),gain=float(os.environ.get('GA','1')),cb=qual); np.save(f'R_{m}.npy',R.numpy()); go('chain BP + state',R); sys.exit()
