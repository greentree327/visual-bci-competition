# pooled linear-Gaussian surrogate link models: windows, history, cuts, shrinkage, and averages of them. usage: g3.py MOUSE
import sys,time,gc,numpy as np; from data import *; m=sys.argv[1]; U=UN[m]; N=2748; rng=np.random.default_rng(0); h=rng.permutation(N)[:500]; te=np.isin(np.repeat(np.arange(N),4),h); t0=time.time()
sq=lambda c,a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32); parts=[];TE=[]
for s in(1,2,3,4):
    x,_=load(m,s); TE.append(cum(x[te])); parts.append(cum(np.concatenate([x[~te],load(m,s,'t1')[0],load(m,s,'t3')[0]])))
parts.append(cum(load(m,5,'t2')[0]))
def F(c,t,e,sg): return np.concatenate([sq(c,min(t+sg*a,t+sg*b),max(t+sg*a,t+sg*b)) for a,b in zip(e[:-1],e[1:])],-1)
def fit(eh,ey,cuts,lam,a,ap=0.):
    G=C=Y=0;k=0; ST=[]
    for p in parts:
        for t in cuts:
            X,B=F(p,t,eh,-1),F(p,t,ey,1); mx,sx,mb,sb=X.mean(0),X.std(0)+.05,B.mean(0),B.std(0)+.05; X=(X-mx)/sx; B=(B-mb)/sb; G=G+X.T@X; C=C+X.T@B; Y=Y+B.T@B; k+=len(X)
        ST.append((mx,sx,mb,sb))   # last cut = 210
    w=np.linalg.solve(G+lam*len(cuts)*np.eye(len(G)),C); R=(Y-w.T@C-C.T@w+w.T@G@w)/k; sh=lambda S:(1-a)*S+a*np.diag(np.diag(S)); return w,np.linalg.inv(sh(R)),np.linalg.inv(sh(Y/k)),ST,eh,ey
def score(M,s,c=None,tp=210,ty=210):
    w,iR,iS,ST,eh,ey=M; c=TE[s] if c is None else c; mx,sx,mb,sb=ST[s]; p=((F(c,tp,eh,-1)-mx)/sx)@w; b=(F(c,ty,ey,1)-mb)/sb; return -.5*((b@iR)*b).sum(1)+p@iR@b.T-.5*((p@iR)*p).sum(1)[:,None]+.5*((b@iS)*b).sum(1)
def rep(q):
    d=np.diag(q); rk=(q>d).sum(0); best=(-9,0)
    for t in(.15,.2,.25,.3,.35,.4,.5,.6,.7,.8,1.): z=q*t; mx=z.max(0); best=max(best,((np.log(len(z))+(d*t-mx-np.log(np.exp(z-mx).sum(0)))).mean(),t))
    return best[0],(rk==0).mean(),np.median(rk),best[1]
if __name__=='__main__':
    H1,H2,H3=[0,2,5,10,20,40,80,130,190],[0,5,15,40,80,190],[0,10,40,120,190]; al={}
    for lab,a in {'fine hist, 5 bins':(H1,[0,2,5,10,20,40],(200,210),3e3,.05),'fine, 2 bins':(H1,[0,20,40],(200,210),3e3,.05),'fine, 1 bin':(H1,[0,40],(200,210),3e3,.05),'mid, 2 bins':(H2,[0,20,40],(200,210),3e3,.05),'coarse, 1 bin':(H3,[0,40],(200,210),3e3,.05),'mid, 3 bins':(H2,[0,10,20,40],(200,210),3e3,.05),
        'fine, 2 bins, cut 210 only':(H1,[0,20,40],(210,),3e3,.05),'fine, 2 bins, 4 cuts':(H1,[0,20,40],(180,190,200,210),3e3,.05),'fine, 2 bins, shrink .2':(H1,[0,20,40],(200,210),3e3,.2),'fine, 5 bins, shrink .3':(H1,[0,2,5,10,20,40],(200,210),3e3,.3),'fine, 2 bins, lam 3e4':(H1,[0,20,40],(200,210),3e4,.05)}.items():
        M=fit(*a); al[lab]=[score(M,s) for s in range(4)]; r=np.mean([rep(q) for q in al[lab]],0); print(m,f'{lab:28s} MI %.3f top1 %.3f rank %.0f T %.2f'%tuple(r),f'{time.time()-t0:.0f}s',flush=True)
    for lab,k in(('avg 1+2 bins',('fine, 1 bin','fine, 2 bins')),('avg 1+2+5s',('fine, 1 bin','fine, 2 bins','fine, 5 bins, shrink .3')),('avg all',tuple(al))): r=np.mean([rep(sum(al[j][s] for j in k)/len(k)) for s in range(4)],0); print(m,f'{lab:28s} MI %.3f top1 %.3f rank %.0f T %.2f'%tuple(r),flush=True)
