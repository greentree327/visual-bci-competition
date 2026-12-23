"""Gate: does a nonlinear network beat the Gaussian term at matching two windows of the SAME trial (residuals, character removed)? x = 40-130 ms, y = 160-250 ms.
Train on three sessions, early-stop on part of the training characters, test on the fourth session AND on characters never used for training. Score = log-probability of the right trial among 512, in nats above chance."""
import sys,time,numpy as np,torch; from data import *; torch.set_num_threads(4); torch.set_flush_denormal(True); N=2748; t0=time.time(); mm=sys.argv[1]; F_=torch.nn.functional
R={}
for s in(1,2,3,4):
    d=load(mm,s)[0]; c=cum(d); U=c.shape[1]; e=[]
    for a,b in((0,40),(40,130),(160,250)): x=np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); q=torch.tensor((x-(x.sum(1,keepdims=True)-x)/3).reshape(4*N,U)); e.append((q-q.mean(0))/(q.std(0)+1e-3))
    R[s]=e; del c,d
g=torch.Generator().manual_seed(0); pc=torch.randperm(N,generator=g); tr,va,te=pc[:2000],pc[2000:2250],pc[2250:]; rows=lambda ch:(4*ch[:,None]+torch.arange(4)).flatten()
X=torch.cat([R[s][1][rows(tr)] for s in(1,2,3)]); Y=torch.cat([R[s][2][rows(tr)] for s in(1,2,3)]); Xv=torch.cat([R[s][1][rows(va)] for s in(1,2,3)]); Yv=torch.cat([R[s][2][rows(va)] for s in(1,2,3)]); Xt,Yt=R[4][1][rows(te)],R[4][2][rows(te)]; n=len(X)
def nce(fn,X,Y,K=512):
    p=torch.randperm(len(X),generator=torch.Generator().manual_seed(1)); o=[]
    for i in range(0,len(X)-K+1,K):
        q=p[i:i+K]; Z=fn(X[q],Y[q]); o.append((torch.log_softmax(Z,1).diag()+torch.log_softmax(Z,0).diag())/2+np.log(K))
    o=torch.cat(o); return o.mean().item(),(o.std()/len(o)**.5).item()
best=None
for sk in(.05,.1,.2,.4):
    sh=lambda C:(1-sk)*C+sk*torch.eye(U)
    Cx,Cy,C=sh(X.T@X/n),sh(Y.T@Y/n),X.T@Y/n
    for sh2 in(.7,.85,1.):
        Cc=C*sh2; H=torch.linalg.solve(Cx,Cc); Rr=Cy-Cc.T@H
        if torch.linalg.eigvalsh(Rr).min()<1e-3: continue
        iR,iS=torch.linalg.inv(Rr),torch.linalg.inv(Cy)
        def fn(x,y,H=H,iR=iR,iS=iS): p=x@H; return (p@iR)@y.T-.5*((p@iR)*p).sum(1)[:,None]-.5*((y@iR)*y).sum(1)+.5*((y@iS)*y).sum(1)
        for a in(.6,.8,1.):
            v=nce(lambda x,y:a*fn(x,y),Xv,Yv)[0]
            if best is None or v>best[0]: best=(v,sk,sh2,a,fn)
v,sk,sh2,a,fn=best; G=lambda x,y:a*fn(x,y); print(mm,f'Gaussian (shrink {sk}, cov x {sh2}, scale {a}): valid {v:.4f} test %.4f +- %.4f'%nce(G,Xt,Yt),f'{time.time()-t0:.0f}s',flush=True)
def net(w,dr,seed):
    torch.manual_seed(seed); m=lambda:torch.nn.Sequential(torch.nn.Linear(U,w),torch.nn.GELU(),torch.nn.Dropout(dr),torch.nn.Linear(w,w),torch.nn.GELU(),torch.nn.Dropout(dr),torch.nn.Linear(w,49)); f,h=m(),m(); torch.nn.init.zeros_(f[-1].weight); torch.nn.init.zeros_(f[-1].bias); al=torch.nn.Parameter(torch.ones(1)); P=[*f.parameters(),*h.parameters(),al]; opt=torch.optim.AdamW(P,lr=1e-3,weight_decay=.05); sc=lambda x,y:al*G(x,y)+f(x)[:,:48]@h(y)[:,:48].T/7+h(y)[:,48]+f(x)[:,48:]; bv=(-9,None); bad=0
    for ep in range(40):
        f.train();h.train()
        for q in torch.randperm(n).split(512):
            if len(q)<512: continue
            Z=sc(X[q],Y[q]); l=torch.arange(512); L=(F_.cross_entropy(Z,l)+F_.cross_entropy(Z.T,l))/2; opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(P,1.); opt.step()
        f.eval();h.eval()
        with torch.no_grad(): v=nce(sc,Xv,Yv)[0]
        if v>bv[0]: bv=(v,[p.detach().clone() for p in P],ep); bad=0
        else: bad+=1
        if bad>=6: break
    with torch.no_grad(): [p.copy_(q) for p,q in zip(P,bv[1])]
    return sc,bv
S_=[]
for w,dr in((128,.3),(512,.5)):
    for seed in(0,1):
        sc,bv=net(w,dr,seed); S_.append(sc)
        with torch.no_grad(): t=nce(sc,Xt,Yt)
        print(mm,f'network width {w} seed {seed}: valid {bv[0]:.4f} (epoch {bv[2]}) test %.4f +- %.4f'%t,f'{time.time()-t0:.0f}s',flush=True)
with torch.no_grad():
    t=nce(lambda x,y:sum(s(x,y) for s in S_)/4,Xt,Yt); print(mm,'average of 4 networks: test %.4f +- %.4f'%t); q=torch.randperm(len(Yt)); print(mm,'shuffled control: %.4f'%nce(lambda x,y:sum(s(x,y) for s in S_)/4,Xt,Yt[q])[0])
