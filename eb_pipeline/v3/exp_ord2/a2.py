"""Do trials that share a predecessor (same round, different day) also share LATER activity? For each character and day pair take the 4x4 matrices of trial similarity, double-centre (removes everything about the character
itself and about the day) and correlate the 0-40 ms matrix with the matrix of a later window. Noise is independent across days, so any correlation = common predecessor (or common slow drift by round). usage: a1.py MOUSE"""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
N=2748; m=sys.argv[1]; X=raw_train(m); U=MICE[m]; rng=np.random.default_rng(0); sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375)
F=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz',allow_pickle=False); print({k:F[k].shape for k in F.files},X[0].shape)
W=[(0,4),(4,8),(8,12),(12,16),(16,20),(20,26),(26,34),(34,42),(42,50)]
def feats(a,b,sub):
    z=[]
    for s in range(4):
        y=sq(X[s],a,b); r=y-y.mean(1,keepdims=True); S=np.cov(r.reshape(-1,U).T)*4/3; S=.95*S+.05*np.diag(np.diag(S)); L=np.linalg.cholesky(np.linalg.inv(S)); 
        if s==0: mu=np.mean([ (lambda q:(q-q.mean((0,1))).mean(1))(sq(X[t],a,b)) for t in range(4)],0)
        z.append((r@L).astype(np.float32))
    if sub:       # keep the directions with the largest repeatable signal (tuned directions), weighted
        L_=L; q=mu@L_; C=q.T@q/N; w,V=np.linalg.eigh(C); V=V[:,-sub:]; z=[a@V for a in z]
    return z
def S(z,ps=None):
    o=np.stack([np.einsum('niu,nju->nij',z[s],z[q] if ps is None else z[q][ps]) for s in range(4) for q in range(s)]); return o-o.mean(2,keepdims=True)-o.mean(3,keepdims=True)+o.mean((2,3),keepdims=True)
NP=12; PS=[rng.permutation(N) for _ in range(NP)]
for sub in(0,25,8):
    Z=[feats(a,b,sub) for a,b in W]; A=[S(z) for z in Z]; B=[[S(z,p) for z in Z] for p in PS]
    for e in(0,1):
        t=[]
        for k in range(len(W)):
            if k==e: continue
            f=lambda Q:(Q[e]*Q[k]).sum((2,3)).mean(); r=f(A); n=np.array([f(b) for b in B]); t.append('%d-%d: %.1f'%(W[k][0]*5,W[k][1]*5,(r-n.mean())/n.std(ddof=1)))
        print(m,'dims',sub or U,'early',W[e][0]*5,'-',W[e][1]*5,'| z of same character minus different characters |',' '.join(t),flush=True)
