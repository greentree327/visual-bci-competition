"""Previous-character effect for Task-3 rows. R known repeats per character, then the unknown trials. Returns p (N x D effect of every previous character), wk (known trials, whitened residual), mu (candidate character mean), wu (unknown trials raw), all in the same whitened space: log LR = p.w - p.p/2, w = wu - mu for a candidate."""
import numpy as np,torch,fitb; from data import *; N=2748; _M={}; T=lambda q:torch.tensor(np.asarray(q,np.float32))
def pv3(ck,cu,mm,s,PV,ts):
    R=len(ck)//N; U=ck.shape[1]; o=torch.load(f'PB_{mm}_1234.pt')
    for x in(1,2,3,4):
        if (mm,x) not in _M: _M[mm,x]=fitb.parts(cum(load(mm,x)[0]))[2]
    f=sum(_M[mm,x] for x in(1,2,3,4) if x!=s)/3@o['V']; f=(f-f.mean(0))/f.std(0)
    def w(a,b):
        g=lambda c:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32); x=g(ck).reshape(N,R,U); m=x.mean(1); e=((x-m[:,None])*R/(R-1)).reshape(R*N,U); sd=e.std(0)+1e-3; return T((e-e.mean(0))/sd),T(m/sd),T(g(cu)/sd)
    A,B=w(0,20),w(20,40); e0=[torch.cat([A[i],B[i]],1) for i in range(3)]; P=[];W=[[],[],[]]
    for (a,b),(B0,L,Bh) in zip(fitb.WY,o['win']):
        y=w(a,b); P.append(PV*(f@Bh))
        for i in range(3): W[i].append(torch.linalg.solve_triangular(L,(y[i]-e0[i]@B0).T,upper=False).T)
    q=(ts/.8)**.5; return torch.cat(P,1)*q,*[torch.cat(x,1)*q for x in W]
