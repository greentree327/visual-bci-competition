# does the state after the first 40 ms add link evidence? cut at 120 ms inside labelled trials; later windows with own-character response removed. usage: g4.py MOUSE
import sys,numpy as np; m=sys.argv[1]; sys.argv=['x',m]; from data import *; N=2748; rng=np.random.default_rng(0); h=rng.permutation(N)[:500]; te=np.isin(np.repeat(np.arange(N),4),h)
sq=lambda c,a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32); cs=[cum(load(m,s)[0]) for s in(1,2,3,4)]
def W(a,b,res,k=.9):
    Z=np.stack([(lambda v:(v-v.mean(0))/(v.std(0)+.05))(sq(c,a,b)) for c in cs])
    if res: r=Z.reshape(4,N,4,-1); Z=(r-k*(r.sum((0,2),keepdims=True)-r)/15).reshape(Z.shape)
    return Z
from g3x import rep
def run(lab,H,Y,lam=1e4,a=.1):
    X=np.concatenate([H[s][~te] for s in range(4)]); B=np.concatenate([Y[s][~te] for s in range(4)]); w=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@B); r=B-X@w; k=len(X); sh=lambda S:(1-a)*S+a*np.diag(np.diag(S)); iR,iS=np.linalg.inv(sh(r.T@r/k)),np.linalg.inv(sh(B.T@B/k)); o=[]
    for s in range(4): b,p=Y[s][te],H[s][te]@w; o.append(rep(-.5*((b@iR)*b).sum(1)+p@iR@b.T-.5*((p@iR)*p).sum(1)[:,None]+.5*((b@iS)*b).sum(1)))
    print(m,f'{lab:62s} MI %.3f top1 %.3f rank %.0f T %.2f'%tuple(np.mean(o,0)),flush=True)
cat=lambda *z:np.concatenate(z,-1)
PRr=cat(*[W(a,b,1) for a,b in((0,40),(40,80),(80,100),(100,110),(110,115),(115,120))]); PR=cat(*[W(a,b,0) for a,b in((0,40),(40,80),(80,100),(100,110),(110,115),(115,120))])
run('raw history -> next 40 ms raw',PR,W(120,160,0)); run('residual history -> next 40 ms residual',PRr,W(120,160,1)); run('residual history -> 40-130 ms later residual only',PRr,cat(W(160,200,1),W(200,250,1)))
run('residual history -> 0-130 ms later residual',PRr,cat(W(120,160,1),W(160,200,1),W(200,250,1))); run('residual history -> 0-130 ms, one late window',PRr,cat(W(120,160,1),W(160,250,1)))
