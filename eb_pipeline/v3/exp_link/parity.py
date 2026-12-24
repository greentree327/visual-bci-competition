"""Is a trial the FIRST or SECOND image of its sync interval? If activity tells, residuals of consecutive trials are ANTI-correlated along some direction. Directions learned on probable pairs of 3 sessions, tested on the 4th; control = same characters, other repeat of j."""
import sys,numpy as np; from data import *; N=2748; ed=[0,20,40,50,60,70,80,100,120,150,180,215,250]
def res(m,s):
    c=cum(load(m,s)[0]); x=np.sqrt(np.stack([c[...,b]-c[...,a] for a,b in zip(ed[:-1],ed[1:])],-1)+.375).astype(np.float32); U=x.shape[1]; x=x.reshape(N,4,-1); x=(x-x.mean(1,keepdims=True))*(4/3)**.5; x=x.reshape(4*N,-1); return x/(x.std(0)+1e-3),U
for m in('mice1','mice2'):
    D={}
    for s in(1,2,3,4):
        x,U=res(m,s); z=np.load(f'ol_{m}_{s}.npz'); i,j,w=z['i'],z['j'],z['w']; k=(w>.3)&(i<4*N)&(j<4*N); i,j=i[k],j[k]; D[s]=(x,i,j); print(m,s,'pairs',len(i),flush=True)
    P=x.shape[1]
    for s in D:
        A=np.zeros((P,P),np.float32); T=np.zeros((P,P),np.float32)
        for t in D:
            if t!=s: x,i,j=D[t]; a,b=x[i],x[j]; C=a.T@b; A+=C+C.T; T+=a.T@a+b.T@b
        T/=np.trace(T)/P; A/=2*sum(len(D[t][1]) for t in D if t!=s); L=np.linalg.cholesky(T+.5*np.eye(P)); Li=np.linalg.inv(L); ev,V=np.linalg.eigh(Li@A@Li.T); W=Li.T@V; x,i,j=D[s]; p=x@W; p/=p.std(0); r=lambda a,b:(p[a]*p[b]).mean(0); real=r(i,j); ctl=np.mean([r(i,j//4*4+(j%4+o)%4) for o in(1,2,3)],0); se=1/len(i)**.5
        print(m,s,'se %.3f'%se,'| most NEGATIVE learned dirs: real',real[:6].round(3),'sum10 %.2f'%real[:10].sum(),'other repeat',ctl[:6].round(3),'sum10 %.2f'%ctl[:10].sum(),'| most positive: real',real[-4:].round(3),'other',ctl[-4:].round(3),flush=True)
