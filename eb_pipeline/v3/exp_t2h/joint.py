"""Session adaptation driven by the combined (pipeline + decoder) posterior, row-cross-fitted. Rows sorted by true glyph (methods are permutation invariant).
usage: python joint.py MOUSE     (session-4 proxy; 'oracle' rows use true labels = upper bound only)"""
import sys; src=open('/home/user/work/exp_hb/comb.py').read().split("def V(arm")[0]; exec(src)
sys.path.insert(0,'/home/user/work/exp_enc'); from common import load_train, noise_cov
P2='/home/user/work/exp_t2c/'; c0=lambda L:L-L.max(1,keepdim=True).values; g=np.load(P2+f'cache/g2_{m}_3.npz'); G2=torch.tensor(g['G2']).double(); G2=G2-G2.mean(0); W0={'mice1':(.39,.43),'mice2':(.46,.46)}[m]; K=8
fold=np.random.default_rng(1).permutation(2748)%K; V={}
for v,nb in (('b5',5),('w4',4)):
    p=np.load(P2+f"cache/prep_{m}_3_gpu_blind{'' if v=='b5' else '_w4'}.npz"); Z=load_train(m,v)[0]; Y=Z[:3].mean(2).astype(float); Vn=np.stack([Z[k].var(1,ddof=1).mean(0) for k in range(3)])
    Es,Et=p['own'].astype(float),p['E'][:3].mean(0).astype(float)
    if v=='b5': Es=.8*Es+.2*g['ridge_src']; Et=.8*Et+.2*g['ridge_t']
    r=Y-Es; t2=np.maximum(np.mean([(r[a]*r[b]).mean(0) for a,b in((0,1),(0,2),(1,2))],0),0); s=Vn.mean(0)/12; T=Et+t2/(t2+s)*r.mean(0); T=T-T.mean(0)
    C=noise_cov(Z[3]); S=(.5*C+.5*np.diag(np.diag(C)))/4+np.diag(p['h']); e,U_=torch.linalg.eigh(torch.tensor(S)); B=torch.tensor(p['B'][:,:,:96]).double(); B=B-B.mean(0)
    V[v]=(torch.tensor(Z[3].mean(1)).double(),torch.tensor(T),(U_/e.sqrt())@U_.T,B,nb)
def ll(x,T,L): tw=T@L; return (x@L)@tw.T-.5*(tw**2).sum(1)[None]
def post(s,it=60):
    L=torch.log_softmax(s.double(),1)
    for _ in range(it): L=L-torch.logsumexp(L,0,keepdim=True); L=L-torch.logsumexp(L,1,keepdim=True)
    return L.exp()
def adapt(P,lb=3000.,lg=5e5):
    out=0
    for x,T,L,B,nb in V.values():
        N,D=x.shape; U=D//nb; PT=P@T; PB=(P@B.reshape(N,-1)).reshape(N,U,-1); PG=P@G2; LL=torch.zeros(N,N,dtype=torch.float64)
        for f in range(K):
            tr=torch.tensor(fold!=f); te=~tr; a_=PT[tr]; mu=a_.mean(0); y=x[tr]; my=y.mean(0); tc=a_-mu; yc=y-my; n=len(y)
            den=(tc**2).reshape(n,U,nb).sum((0,2)); kap=.05*n*(T**2).mean(0).reshape(U,nb).sum(1); a=(((tc*yc).reshape(n,U,nb).sum((0,2))+kap)/(den+kap+1e-9)).clamp(0,3).repeat_interleave(nb)
            new=my-a*mu+a*T; r=yc-a*tc
            X=PB[tr].permute(1,0,2); R=r.reshape(n,U,nb).permute(1,0,2); w=torch.linalg.solve(X.mT@X+lb/4*torch.eye(X.shape[2],dtype=torch.float64),X.mT@R)
            r=(R-X@w).permute(1,0,2).reshape(n,D); new=new+(B.permute(1,0,2)@w).permute(1,0,2).reshape(N,D)
            q=PG[tr]; new=new+G2@torch.linalg.solve(q.T@q+lg/4*torch.eye(q.shape[1],dtype=torch.float64),q.T@r); LL[te]=ll(x[te],new,L)
        out=out+LL/2
    return c0(out).float()
base=None
def rep(k,ms):
    global base
    C,w=cf(ms); h=hits(C); base=h if base is None else base; df=h-base; print(f'{m} {k:30s} nll {nll(C):.3f} 1-1 {h.mean():.4f} diff {df.mean():+.4f} +- {df.std()/2748**.5:.4f} w',[round(z,2) for z in w.tolist()],flush=True)
init=c0(sum(ll(x,T,L) for x,T,L,_,_ in V.values())/2).float(); rep('v5',[P,H]); rep('no adaptation',[init,H])
Q=post(W0[0]*P+W0[1]*H)
for i in range(3):
    A=adapt(Q); rep(f'joint adapt round {i+1}',[A,H]); rep(f'  + v5',[P,A,H]); w=fit([A,H],torch.ones(2748,dtype=torch.bool)) if i<0 else torch.tensor(W0); Q=post(w[0]*A+w[1]*H)
A=adapt(torch.eye(2748,dtype=torch.float64)); rep('ORACLE labels',[A,H]); A=adapt(torch.eye(2748,dtype=torch.float64),300.,5e4); rep('ORACLE weaker ridge',[A,H])
