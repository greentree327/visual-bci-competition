# link model, all recordings of a mouse, linear-Gaussian start + network. usage: l2.py MOUSE EPOCHS
import sys,time,numpy as np,torch,gc; from data import *; import data as D_; import torch.nn as nn,torch.nn.functional as F
D_.PRE[:]=[0,2,5,10,20,40,80,130,190]; D_.POST[:]=[0,2,5,10,20,40]
m,EP=sys.argv[1],int(sys.argv[2]); torch.set_num_threads(2); torch.manual_seed(0); rng=np.random.default_rng(0); t0=time.time(); ch=rng.permutation(2748)[:500]
tr=[];TE={}
for s in(1,2,3,4):
    x,y=load(m,s); te=np.isin(np.repeat(np.arange(2748),4),ch); tr.append((s,x[~te])); TE[s]=cum(x[te])
    for k in('t1','t3'): tr.append((s,load(m,s,k)[0]))
tr.append((5,load(m,5,'t2')[0])); se=np.concatenate([np.full(len(x),s) for s,x in tr]); X=np.concatenate([x for _,x in tr]); del tr; gc.collect(); n=len(X); print(m,'trials',n,flush=True)
sess=[np.where(se==s)[0] for s in range(1,6)]
def feats(x,t,s): c=cum(x); return (pre(c,t)-M1[s])/S1[s],(post(c,t)-M2[s])/S2[s]
M1,S1,M2,S2={},{},{},{}
for s in range(1,6): q=cum(X[rng.choice(sess[s-1],4000,False)]); a,b=pre(q,210),post(q,210); M1[s],S1[s],M2[s],S2[s]=a.mean(0),a.std(0)+.03,b.mean(0),b.std(0)+.03
# linear-Gaussian solution on half of the trials at random cuts
G=C=Y=0;k=0
for i in range(0,n,2000):
    ix=np.arange(i,min(i+2000,n)); s=se[ix[0]]; ix=ix[se[ix]==s]; a,b=feats(X[ix],int(rng.integers(200,211)),s); a=a-a.mean(0);b=b-b.mean(0); G=G+a.T@a; C=C+a.T@b; Y=Y+b.T@b; k+=len(ix)
W=np.linalg.solve(G+3e3*np.eye(len(G)),C); sh=lambda S,a=.05:(1-a)*S+a*np.diag(np.diag(S)); S0=sh(Y/k); R=sh((Y-W.T@C-C.T@W+W.T@G@W)/k); L=np.linalg.cholesky(np.linalg.inv(R)); iS0=np.linalg.inv(S0)
d1,d2=len(G),len(Y); T=lambda q:torch.tensor(np.asarray(q,np.float32)); PW=T(W@L); PL=T(L); K0=T(L.T@L-iS0)
class Net(nn.Module):
    def __init__(s,h=768,k=192):
        super().__init__(); s.PW=nn.Parameter(PW.clone()); s.PL=nn.Parameter(PL.clone()); mk=lambda d,o:nn.Sequential(nn.Dropout(.2),nn.Linear(d,h),nn.GELU(),nn.Dropout(.4),nn.Linear(h,o)); s.f=mk(d1,k+1); s.g=mk(d2,k+1); s.u=nn.Linear(d1,k,bias=False); nn.init.zeros_(s.g[-1].weight); nn.init.zeros_(s.g[-1].bias)
    def forward(s,a,b):   # score[i,j]= log p(b_j|a_i)/p(b_j)
        p,q=a@s.PW,b@s.PL; r=p@q.T-.5*(p**2).sum(1)[:,None]-.5*((b@K0)*b).sum(1); u,v=s.f(a),s.g(b); return r+u[:,:-1]@v[:,:-1].T/8+v[:,-1]
net=Net(); lin=[net.PW,net.PL]; o=torch.optim.AdamW([{'params':lin,'lr':1e-4,'weight_decay':0},{'params':[p for q in(net.f,net.g) for p in q.parameters()],'lr':1e-3,'weight_decay':.1}])
def ev(s,k=2000):
    net.eval(); c=TE[s]; a,b=(pre(c,210)-M1[s])/S1[s],(post(c,210)-M2[s])/S2[s]
    with torch.no_grad(): q=net(T(a[:k]),T(b[:k])); d=q.diag(); r=(q>d).sum(0).float(); mi=np.log(k)-F.cross_entropy(q.T,torch.arange(k)).item()
    net.train(); return f's{s} MI {mi:.2f} top1 {(r==0).float().mean():.3f} rank {r.median():.0f} LLR {d.mean():.2f}'
print(m,'linear:',' | '.join(ev(s) for s in TE),f'{time.time()-t0:.0f}s',flush=True); BS=768; bat=sum(len(q)//BS for q in sess); sch=torch.optim.lr_scheduler.OneCycleLR(o,[1e-4,1e-3],total_steps=EP*bat+1)
for e in range(EP):
    L_=[(s+1,ix) for s,q in enumerate(sess) for ix in rng.permutation(q)[:len(q)//BS*BS].reshape(-1,BS)]; rng.shuffle(L_) if False else None; tot=0
    for j in rng.permutation(len(L_)):
        s,ix=L_[j]; a,b=feats(X[ix],int(rng.integers(196,211)),s); q=net(T(a),T(b)); l=(F.cross_entropy(q,torch.arange(BS))+F.cross_entropy(q.T,torch.arange(BS)))/2; o.zero_grad(); l.backward(); o.step(); sch.step(); tot+=l.item()/len(L_)
    print(m,'epoch',e+1,'train %.2f'%(np.log(BS)-tot),'|',' | '.join(ev(s) for s in TE),f'{time.time()-t0:.0f}s',flush=True); torch.save(dict(net=net.state_dict(),M1=M1,S1=S1,M2=M2,S2=S2,K0=K0,ch=ch),f'l2_{m}.pt')
