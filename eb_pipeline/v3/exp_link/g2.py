# surrogate information: linear-Gaussian link model with/without the character's mean late response (leave-one-out) and with different windows / histories. usage: g2.py MOUSE
import sys,numpy as np; from data import *; m=sys.argv[1]; U=UN[m]; N=2748; rng=np.random.default_rng(0); h=rng.permutation(N); te=np.isin(np.repeat(np.arange(N),4),h[:500]); sh=lambda S,a:(1-a)*S+a*np.diag(np.diag(S))
sq=lambda c,a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32); cs=[cum(load(m,s)[0]) for s in(1,2,3,4)]
def W(t,e): return np.stack([(lambda v:(v-v.mean(0))/(v.std(0)+.05))(np.concatenate([sq(c,t-a,t-b) for a,b in zip(e[1:],e[:-1])],-1)) for c in cs])
def loo(Z): r=Z.reshape(4,N,4,-1); return ((r.sum((0,2),keepdims=True)-r)/15).reshape(Z.shape)
def run(lab,H,Y,s,lam=3e3,a=.05):
    X,y=H[s],Y[s]; A,B=X[~te],y[~te]; A=A-A.mean(0);B=B-B.mean(0); w=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@B); r=B-A@w; k=len(A)
    iR,iS=np.linalg.inv(sh(r.T@r/k,a)),np.linalg.inv(sh(B.T@B/k,a)); at,bt=X[te]-X[~te].mean(0),y[te]-y[~te].mean(0); p=at@w; q=-.5*(bt@iR*bt).sum(1)+p@iR@bt.T-.5*((p@iR)*p).sum(1)[:,None]+.5*((bt@iS)*bt).sum(1); d=np.diag(q); rk=(q>d).sum(0); best=-9
    for t in(.15,.2,.25,.3,.35,.4,.5,.6,.8): z=q*t; mx=z.max(0); best=max(best,(np.log(len(z))+(d*t-mx-np.log(np.exp(z-mx).sum(0)))).mean())
    return best,(rk==0).mean(),np.median(rk)
for s in((1,2) if m=='mice1' else (0,3)):
    Y5=W(250,[0,20,30,35,38,40]); Y2=W(250,[0,20,40]); H=W(210,[0,2,5,10,20,40,80,130,190]); C1=loo(W(210,[0,20,40,80])); C2=loo(W(250,[0,20,40]))
    for lab,X,Y in(('5-bin post, base',H,Y5),('2-bin post, base',H,Y2),('+ char mean before cut',np.concatenate([H,C1],-1),Y2),('+ char mean after cut (leave-one-out, optimistic)',np.concatenate([H,C1,C2],-1),Y2),('5-bin + char mean before',np.concatenate([H,C1],-1),Y5)): print(m,s+1,f'{lab:50s} MI %.2f top1 %.3f rank %.0f'%run(lab,X,Y,s),flush=True)
