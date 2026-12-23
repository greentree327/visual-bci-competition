# does the average late response of the preceding character (other trials, all sessions) sharpen the link? usage: tp.py MOUSE. Held-out characters, cut 210 for testing; ridge over [own history, template history].
import sys,time,gc; m=sys.argv[1]; sys.argv=['x',m]; import numpy as np; from data import *; exec(open('g3.py').read().split("parts=[];TE=[]")[0].split("U=UN[m];")[0].replace('m=sys.argv[1];','')+"\nU=UN[m]; N=2748; rng=np.random.default_rng(0); h=rng.permutation(N)[:500]; te=np.isin(np.repeat(np.arange(N),4),h); t0=time.time(); sq=lambda c,a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32)")
exec([l for l in open('g3.py') if l.startswith('def F(')][0]); src=open('g3.py').read(); exec(src[src.index('def rep(q)'):src.index("if __name__")]); H1,EY,HT=[0,2,5,10,20,40,80,130,190],[0,20,40],[0,20,40,80,130,190]; C_=[cum(load(m,s)[0]) for s in(1,2,3,4)]
z=lambda X:(X-X.mean(0))/(X.std(0)+.05)
def pack(t):
    A=[z(F(c,t,H1,-1)) for c in C_]; B=[z(F(c,t,EY,1)) for c in C_]; H=[z(F(c,t,HT,-1)).reshape(N,4,-1) for c in C_]; tot=sum(x.sum(1) for x in H)
    return A,B,[((tot[:,None]-x)/15).reshape(4*N,-1)*3 for x in H]
P={t:pack(t) for t in(190,200,210)}; print('features',f'{time.time()-t0:.0f}s',flush=True)
def run(lab,f,lam,a=.1):
    G=C=Y=0;k=0
    for t in P:
        for s in range(4): X=f(t,s)[~te]; B=P[t][1][s][~te]; G=G+X.T@X; C=C+X.T@B; Y=Y+B.T@B; k+=len(X)
    w=np.linalg.solve(G+np.diag(np.full(len(G),lam*3.)),C); R=(Y-w.T@C-C.T@w+w.T@G@w)/k; sh=lambda S:(1-a)*S+a*np.diag(np.diag(S)); iR,iS=np.linalg.inv(sh(R)),np.linalg.inv(sh(Y/k)); r=[]
    for s in range(4): p=f(210,s)[te]@w; b=P[210][1][s][te]; r.append(rep(-.5*((b@iR)*b).sum(1)+p@iR@b.T-.5*((p@iR)*p).sum(1)[:,None]+.5*((b@iS)*b).sum(1)))
    print(m,f'{lab:34s} MI %.3f top1 %.3f rank %.0f T %.2f'%tuple(np.mean(r,0)),f'{time.time()-t0:.0f}s',flush=True)
pm=np.random.default_rng(1).permutation(N); 
for lam in(1e4,3e4): run(f'own history, ridge {lam:.0e}',lambda t,s:P[t][0][s],lam)
for lam in(1e4,3e4): run(f'own + template, ridge {lam:.0e}',lambda t,s:np.concatenate([P[t][0][s],P[t][2][s]],1),lam)
run('own + wrong template',lambda t,s:np.concatenate([P[t][0][s],P[t][2][s].reshape(N,4,-1)[pm].reshape(4*N,-1)],1),3e4); run('template alone',lambda t,s:P[t][2][s],3e4)
