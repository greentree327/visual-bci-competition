# network on top of the good linear link model (coarse post bins), all recordings, unit dropout. usage: l3.py MOUSE EPOCHS
import sys,time,gc,numpy as np,torch; m,EP,SEED=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); sys.argv=['x',m]; exec(open('g3.py').read().split("if __name__")[0]); import torch.nn as nn,torch.nn.functional as FN; torch.set_num_threads(2); torch.manual_seed(SEED); T=lambda q:torch.tensor(np.asarray(q,np.float32))
z=np.load(f'MA_{m}.npz'); w,iR,iS=T(z['w']),T(z['iR']),T(z['iS']); H1,EY=list(z['eh']),list(z['ey']); CU=(190,200,210); D1,D2=[],[]
for p in parts: D1.append([]);D2.append([]); [(D1[-1].append(T((X-X.mean(0))/(X.std(0)+.05))),D2[-1].append(T((B-B.mean(0))/(B.std(0)+.05)))) for t in CU for X,B in [(F(p,t,H1,-1),F(p,t,EY,1))]]
ST=[(lambda X,B:(X.mean(0),X.std(0)+.05,B.mean(0),B.std(0)+.05))(F(p,210,H1,-1),F(p,210,EY,1)) for p in parts]; del parts; gc.collect(); TX=[(T((F(TE[s],210,H1,-1)-ST[s][0])/ST[s][1]),T((F(TE[s],210,EY,1)-ST[s][2])/ST[s][3])) for s in range(4)]; nh,ny=len(H1)-1,len(EY)-1
rate=lambda x,k:x.view(len(x),k,U).mean(2)*3   # population activity per window, explicit
class Net(nn.Module):
    def __init__(s,h=512,k=96):
        super().__init__(); s.w=nn.Parameter(w.clone()); s.a=nn.Parameter(torch.tensor(.6)); mk=lambda d,o:nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Dropout(.5),nn.Linear(h,h),nn.GELU(),nn.Dropout(.4),nn.Linear(h,o)); s.f=mk(w.shape[0]+nh+U*ny,k+1); s.g=mk(w.shape[1]+ny,k+1); s.lk=nn.Parameter(torch.tensor(0.)); nn.init.normal_(s.g[-1].weight,std=.003); nn.init.zeros_(s.g[-1].bias)
    def emb(s,x,y):
        if s.training: mk=(torch.rand(1,1,U)>.15).float(); xd=(x.view(-1,nh,U)*mk).flatten(1); mk=(torch.rand(1,1,U)>.15).float(); yd=(y.view(-1,ny,U)*mk).flatten(1)
        else: xd,yd=x,y
        p=x@s.w; return p,s.f(torch.cat([xd,rate(x,nh),p],1)),s.g(torch.cat([yd,rate(y,ny)],1))
    def forward(s,x,y): p,u,v=s.emb(x,y); q=-.5*((y@iR)*y).sum(1)+p@iR@y.T-.5*((p@iR)*p).sum(1)[:,None]+.5*((y@iS)*y).sum(1); return s.a*q+u[:,:-1]@v[:,:-1].T/4+v[:,-1]+u[:,-1:]*0
rng=np.random.default_rng(100+SEED); net=Net(); o=torch.optim.AdamW([{'params':[net.a],'lr':1e-3,'weight_decay':0},{'params':[net.w],'lr':3e-5,'weight_decay':0},{'params':[*net.f.parameters(),*net.g.parameters()],'lr':8e-4,'weight_decay':.2}]); BS=1536; t0=time.time()
def ev():
    net.eval(); r=[]
    with torch.no_grad():
        for x,y in TX: q=net(x,y); d=q.diag(); rk=(q>d).sum(0).float(); r.append((np.log(len(q))-FN.cross_entropy(q.T,torch.arange(len(q))).item(),(rk==0).float().mean().item(),rk.median().item()))
    net.train(); return 'MI %.3f top1 %.3f rank %.1f'%tuple(np.mean(r,0))
print(m,'start',ev(),flush=True); L0=[(s,b) for s in range(5) for b in range(len(D1[s][0])//BS)]; sch=torch.optim.lr_scheduler.OneCycleLR(o,[1e-3,3e-5,8e-4],total_steps=EP*len(L0)+1); best=0
for e in range(EP):
    pm=[torch.randperm(len(d[0])) for d in D1]; tot=0
    for j in rng.permutation(len(L0)):
        s,b=L0[j]; ix=pm[s][b*BS:(b+1)*BS]; c=int(rng.integers(3)); q=net(D1[s][c][ix],D2[s][c][ix]); l=(FN.cross_entropy(q,torch.arange(BS))+FN.cross_entropy(q.T,torch.arange(BS)))/2; o.zero_grad(); l.backward(); o.step(); sch.step(); tot+=l.item()/len(L0)
    if e%4==3 or e==EP-1: print(m,'epoch',e+1,'train %.3f'%(np.log(BS)-tot),ev(),f'a {net.a.item():.2f} {time.time()-t0:.0f}s',flush=True); torch.save(net.state_dict(),f'l3s{SEED}_{m}.pt')
