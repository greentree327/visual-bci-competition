# contrastive link model on cuts inside trials. usage: l1.py MOUSE SESSION EPOCHS
import sys,time,numpy as np,torch; from data import *; import torch.nn as nn,torch.nn.functional as F
m,s,EP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); torch.set_num_threads(2); torch.manual_seed(0); rng=np.random.default_rng(0); t0=time.time()
x,y=load(m,s); c=cum(x); del x; ch=rng.permutation(2748); te=np.isin(y,np.unique(y)[ch[:500]]); C,Ct=c[~te],c[te]; TS=np.arange(170,211)
s1=1/(pre(C[:3000],210).std(0)+.05); s2=1/(post(C[:3000],210).std(0)+.05); m1,m2=pre(C[:3000],210).mean(0),post(C[:3000],210).mean(0)
A=lambda c,t:torch.tensor((pre(c,t)-m1)*s1); B=lambda c,t:torch.tensor((post(c,t)-m2)*s2)
class T(nn.Module):
    def __init__(s,d,h=512,k=128): super().__init__(); s.l=nn.Linear(d,k); s.n=nn.Sequential(nn.Dropout(.3),nn.Linear(d,h),nn.GELU(),nn.Dropout(.4),nn.Linear(h,k)); s.b=nn.Linear(d,1); nn.init.zeros_(s.n[-1].weight)
    def forward(s,x): return s.l(x)*.1+s.n(x),s.b(x)*.1
f,g=T(len(m1)),T(len(m2)); ps=[*f.parameters(),*g.parameters()]; o=torch.optim.AdamW(ps,1e-3,weight_decay=.1); BS=1024; n=len(C); st=EP*(n//BS); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=st+1)
def S(a,b): (u,bu),(v,bv)=f(a),g(b); return u@v.T/8+bu+bv.T
def ev(c,t,k=2000):
    f.eval();g.eval(); 
    with torch.no_grad(): q=S(A(c[:k],t),B(c[:k],t)); d=q.diag(); r=(q>d[:,None]).sum(1).float(); r2=(q>d[None]).sum(0); mi=np.log(k)-F.cross_entropy(q.T,torch.arange(k)).item()
    f.train();g.train(); return f'MI bound {mi:.2f} nats top1 {(r==0).float().mean():.3f} rank {r.median():.0f}'
for e in range(EP):
    for ix in rng.permutation(n)[:n//BS*BS].reshape(-1,BS):
        t=int(rng.choice(TS)); q=S(A(C[ix],t),B(C[ix],t)); l=(F.cross_entropy(q,torch.arange(BS))+F.cross_entropy(q.T,torch.arange(BS)))/2; o.zero_grad(); l.backward(); o.step(); sch.step()
    if e%5==4 or e==EP-1: print(m,s,'epoch',e+1,'train %.2f'%(np.log(BS)-l.item()),'| held-out',ev(Ct,210),f'{time.time()-t0:.0f}s',flush=True)
torch.save((f.state_dict(),g.state_dict(),m1,m2,s1,s2),f'l1_{m}_{s}.pt')
