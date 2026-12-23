# single fixed order: within a session the 4 trials of c pair one-to-one with the 4 trials of its predecessor p (permanent over pairings)
from ordlib import *
def permE(a,b,c,cl=20.,miss=.2,rows=None,prior=None):
    rows=np.arange(N) if rows is None else rows; E=torch.zeros(len(rows),N); bb=.5*(b**2).sum(1); sp=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)),((2,3),(0,1)),((1,3),(0,2)),((1,2),(0,3))]
    for i in range(0,len(rows),115):
        ix=T(rows[i:i+115]); j=(ix[:,None]*4+torch.arange(4)).flatten(); D=a[j]@b.T+c[j][:,None]-bb
        M=((1-miss)*torch.exp(D.clamp(max=cl))+miss).view(-1,4,N,4).permute(1,3,0,2).contiguous()    # r,r',c,p
        if prior is not None: M*=prior(ix)
        p2=lambda r1,r2,u,v:M[r1,u]*M[r2,v]+M[r1,v]*M[r2,u]
        S=0
        for (u,v),(x,y) in sp: S=S+p2(0,1,u,v)*p2(2,3,x,y)
        E[i:i+115]=torch.log(S/24)
    return E
