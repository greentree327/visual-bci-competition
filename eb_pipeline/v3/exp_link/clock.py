"""Session clock? With slow drift, the repeats of a character lie in different rounds, so along the drift direction the character MEANS vary less than chance (between/within variance ratio F < 1). A stimulus signal gives F > 1, chance gives 1.
Directions with the lowest F are found on half of the characters and tested on the other half. Positive control: an artificial linear drift added to the same data with characters assigned to rounds."""
import numpy as np,torch; from data import *; N=2748; rng=np.random.default_rng(0); T=torch.tensor
def stat(x,lab):   # x: N,4,U
    x=(x-x.mean((0,1)))/(x.std((0,1))+1e-3); o=[]; U=x.shape[2]
    for h in range(6):
        p=rng.permutation(N); a,b=x[p[:N//2]],x[p[N//2:]]
        def cv(z): m=z.mean(1); B=4*np.cov(m.T); e=(z-m[:,None]).reshape(-1,U); return B,e.T@e/(len(z)*3)
        Ba,Wa=cv(a); Bb,Wb=cv(b); L=np.linalg.inv(np.linalg.cholesky(Wa+.02*np.eye(U))); ev,V=np.linalg.eigh(L@Ba@L.T); D=L.T@V[:,:5]; o.append(((D*(Bb@D)).sum(0)/(D*(Wb@D)).sum(0)))
    o=np.array(o); print(f'   {lab:34s} held-out F of the 5 lowest directions',o.mean(0).round(3),'(chance 1.00 +- %.3f per split)'%((2/(N/2)+2/(1.5*N))**.5),flush=True)
for mm in('mice1','mice2'):
    for s in(1,2,3,4):
        c=cum(load(mm,s)[0]); U=c.shape[1]; print(mm,s)
        for a,b in((0,40),(0,250)):
            x=np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float64).reshape(N,4,U); stat(x,f'{a}-{b} ms real')
            y=x.reshape(4*N,U)[rng.permutation(4*N)].reshape(N,4,U); stat(y,f'{a}-{b} ms trials shuffled')
            if s==1:
                r=np.argsort(rng.random((N,5)),1)[:,:4]; tt=(r+rng.random((N,4)))/5-.5; d=rng.normal(size=U); 
                for amp in(.1,.2,.4): stat(x+amp*tt[...,None]*d*x.std((0,1)),f'{a}-{b} ms artificial drift {amp}')
