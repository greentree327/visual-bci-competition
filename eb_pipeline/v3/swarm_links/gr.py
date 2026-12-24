"""Residual information beyond the present score: gradient of the contrastive likelihood (same-round candidates) in whitened feature space, across-session products, boosting of directions.
usage: gr.py MOUSE TEST TRAIN,.."""
import sys; exec(open('cc.py').read().split("if __name__")[0])
class R:   # per round: unique candidate trials, weights matrix, present score, mask
    def __init__(o,s):
        o.p=[]
        for r in range(5):
            k=s.rr==r; I,ii=np.unique(s.i[k],return_inverse=True); J,jj=np.unique(s.j[k],return_inverse=True); W=np.zeros((len(I),len(J)),np.float32); W[ii,jj]=s.wt[k]; pr=torch.tensor(np.asarray(s.D[I])[:,J].astype(np.float32)/10); a,b=torch.tensor(I//4),torch.tensor(J//4); pr[(a[:,None]==b[None])]=-1e4; o.p.append((I,J,torch.tensor(W),pr))
def masks(q,W,J):   # row candidates: other repeats of the same target character are dropped from the denominator only when they carry no weight
    return q
def loss(q,W): lr=torch.log_softmax(q,1); lc=torch.log_softmax(q,0); return .5*(W*(lr+lc)).sum()
def lossn(q,W):  # gain in nats per unit weight relative to uniform
    return loss(q,W)/W.sum()+.5*np.log(len(q))+.5*np.log(q.shape[1])
def grad(s,o,x,y,G=None,uv=None):   # sum over pairs of (x y' observed - expected)
    C=0; n=0
    with torch.no_grad():
        for I,J,W,pr in o.p: q=pr if G is None else G(uv[0][I],uv[1][J],pr); E=W-.5*(W.sum(1,keepdim=True)*torch.softmax(q,1)+W.sum(0,keepdim=True)*torch.softmax(q,0)); C=C+x[I].T@(E.numpy()@y[J]); n+=W.sum().item()
    return C,n
def ll(o,G,uv,per=False):
    with torch.no_grad(): v=[lossn(G(uv[0][I],uv[1][J],pr) if G else pr,W).item() for I,J,W,pr in o.p]
    return np.mean(v)
def fitg(Os,uvs,K,c0=None,st=150,l2=0.): 
    G=Gate(K,np.zeros(K)); 
    if c0 is not None: G.c.data[:len(c0)]=torch.tensor(c0)
    o=torch.optim.Adam([{'params':[G.a],'lr':1e-2},{'params':[G.c],'lr':2e-2},{'params':[G.h],'lr':5e-3}])
    for t in range(st): z=t%len(Os); I,J,W,pr=Os[z].p[t//len(Os)%5]; l=-loss(G(uvs[z][0][I],uvs[z][1][J],pr),W)/W.sum()+l2*G.c.abs().sum(); o.zero_grad(); l.backward(); o.step()
    return G
if __name__=='__main__':
    m,te,tr=sys.argv[1],int(sys.argv[2]),[int(x) for x in sys.argv[3].split(',')]; K1=int(os.environ.get('K1','12')); NB=int(os.environ.get('NB','4')); SS={s:S(m,s) for s in tr+[te]}; OO={s:R(SS[s]) for s in tr+[te]}; n=sum(len(SS[s].x) for s in tr); Wx=isq(sum(SS[s].x.T@SS[s].x for s in tr)/n,LAM).astype(np.float32); Wy=isq(sum(SS[s].y.T@SS[s].y for s in tr)/n,LAM).astype(np.float32); X={s:SS[s].x@Wx for s in SS}; Y={s:SS[s].y@Wy for s in SS}
    for s in SS: P('session',s,'present score, nats per link against same-round candidates %.4f'%ll(OO[s],None,None))
    f=lambda q,sd:torch.tensor(np.clip(q/sd,-4,4),dtype=torch.float32); A=np.zeros((X[tr[0]].shape[1],0),np.float32); B=np.zeros((Y[tr[0]].shape[1],0),np.float32); G=None; uv={s:None for s in SS}
    for b in range(NB+1):
        g={s:grad(SS[s],OO[s],X[s],Y[s],G,uv[s]) for s in SS}; M={s:c/n_ for s,(c,n_) in g.items()}; fr=1.
        ip=[(M[a]*M[q]).sum() for a in tr for q in tr if q<a]; ti=[(M[a]*M[te]).sum() for a in tr]; P(f'boost {b}: across-session product of residual gradients: train pairs',np.round(ip,3),'train x TEST',np.round(ti,3),'(half of it is roughly nats per link still to gain at unit curvature)')
        if b==NB: break
        C=sum(M[s] for s in tr)/len(tr); U_,sv,Vt=np.linalg.svd(C,full_matrices=False); a,c=U_[:,:K1],Vt[:K1].T; print('   sv',sv[:6].round(3),'same directions in TEST',np.array([a[:,k]@M[te]@c[:,k] for k in range(6)]).round(3)); A,B=np.concatenate([A,a],1),np.concatenate([B,c],1); uv={s:(lambda p,q:(f(p,p.std(0)),f(q,q.std(0))))(X[s]@A,Y[s]@B) for s in SS}; G=fitg([OO[s] for s in tr],[uv[s] for s in tr],A.shape[1],None if G is None else G.c.detach().numpy())
        P(f'  after {A.shape[1]} directions a {G.a.item():.2f}: '+' '.join(f'{"TEST" if s==te else "train"} {s} {ll(OO[s],G,uv[s]):.4f}' for s in SS))
