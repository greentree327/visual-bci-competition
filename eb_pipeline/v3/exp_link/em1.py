"""Learn the link score at REAL trial boundaries from probable links (multi-instance likelihood), folds over the successor character. usage: em1.py MOUSE SFILE OUT STEPS
score = T*old + low-rank bilinear(pre features + character mean, post windows with own character removed)"""
import sys,time,numpy as np,torch; from data import *; import torch.nn as nn; m,SF,OUT,ST=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); torch.set_num_threads(2); torch.manual_seed(0); N=2748; n=4*N; U=UN[m]; t0=time.time()
sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375); PW=[(130,170),(170,210),(210,230),(230,250)]; QW=[(0,10),(10,20),(20,40),(40,60),(60,80),(80,100),(100,130),(130,170),(170,250)]
R=[];Q=[]
for s in(1,2,3,4):
    x=load(m,s)[0]; st=lambda v:(v-v.mean(0))/(v.std(0)+.05); R.append(st(np.concatenate([sq(x,*w) for w in PW],-1))); Q.append(st(np.concatenate([sq(x,*w) for w in QW],-1)))
R=np.stack(R).reshape(4,N,4,-1); Q=np.stack(Q).reshape(4,N,4,-1); cm=R.mean((0,2)); ev=R.reshape(16,N,-1).var(0).mean(0)/16; cm=cm*np.clip(1-ev/cm.var(0),0,1)/(cm.std(0)+1e-3)
sm=Q.sum((0,2),keepdims=True); Q[...,3*U:]-=((sm-Q)/15)[...,3*U:]*.8
F1=[torch.tensor(np.concatenate([R[s].reshape(n,-1),np.repeat(cm,4,0)],-1),dtype=torch.float32) for s in range(4)]; F2=[torch.tensor(Q[s].reshape(n,-1),dtype=torch.float32) for s in range(4)]
OLD=[torch.tensor(np.load(f'LR_{m}_{s}.npy')) for s in(1,2,3,4)]; d1,d2=F1[0].shape[1],F2[0].shape[1]; del R,Q
S=torch.tensor(np.load(SF)); P=torch.sigmoid(S+np.log(5/N)); P.fill_diagonal_(0); La,Lb=torch.where(P>.25); Lw=P[La,Lb]; fold=torch.tensor(np.random.default_rng(7).integers(0,3,N)); print(m,'links',len(La),'expected true',Lw.sum().item(),f'{time.time()-t0:.0f}s',flush=True)
class Net(nn.Module):
    def __init__(s,k=48): super().__init__(); s.f=nn.Linear(d1,k,bias=False); s.g=nn.Linear(d2,k,bias=False); s.T=nn.Parameter(torch.tensor(1.)); nn.init.normal_(s.f.weight,std=.02); nn.init.normal_(s.g.weight,std=.02); s.dr=nn.Dropout(.3)
    def forward(s,a,b,o,new=True): return s.T*o+(s.f(s.dr(a))@s.g(s.dr(b)).T if new else 0)
def mil(sc,B):  # sc: 4B x 4B, links on the block diagonal
    l=sc-torch.logsumexp(sc,0,keepdim=True)-torch.logsumexp(sc,1,keepdim=True); l=l-torch.logsumexp(l.flatten(),0)+2*np.log(4*B); l=l-(torch.logsumexp(l,0,keepdim=True)-np.log(4*B)); 
    return torch.log(.36+.04*l.view(B,4,B,4).diagonal(dim1=0,dim2=2).permute(2,0,1).clamp(max=12).exp().sum((1,2)))
tix=lambda c:(4*c[:,None]+torch.arange(4)).flatten()
def bt(net,a,b,s,new): i,j=tix(a),tix(b); return mil(net(F1[s][i],F2[s][j],OLD[s][i][:,j].float().clamp(-12,12),new),len(a))
def ev(net,te,new):
    net.eval(); o=[]
    with torch.no_grad():
        for s in range(4):
            r=[]; ix=te[torch.argsort(torch.rand(len(te),generator=torch.Generator().manual_seed(s)))]
            for q in ix.split(256):
                if len(q)>100: r.append(torch.stack([bt(net,La[q],Lb[q],s,new),Lw[q]]))
            r=torch.cat(r,1); h=r[1]>.8; o.append(((r[0]*r[1]).sum()/r[1].sum()).item()); o.append(r[0][h].mean().item())
    net.train(); return 'all %.3f | strong %.3f'%(np.mean(o[::2]),np.mean(o[1::2]))
nets=[]
for f in range(3):
    te=torch.where(fold[Lb]==f)[0]; tr=torch.where(fold[Lb]!=f)[0]; net=Net(); o=torch.optim.AdamW([{'params':[net.T],'weight_decay':0},{'params':[net.f.weight,net.g.weight],'weight_decay':1.}],1e-3); print(m,'fold',f,'held-out evidence per recording, old:',ev(net,te,False),flush=True); B=192
    for k in range(ST):
        q=tr[torch.multinomial(Lw[tr],B)]; s=k%4; l=-bt(net,La[q],Lb[q],s,True).mean(); o.zero_grad(); l.backward(); o.step()
        if k+1 in(ST//4,ST//2,ST): print(m,'fold',f,'step',k+1,'train %.3f'%-l.item(),'T %.2f'%net.T.item(),'held-out:',ev(net,te,True),'| old part only:',ev(net,te,False),f'{time.time()-t0:.0f}s',flush=True)
    nets.append(net.state_dict())
torch.save((nets,fold),OUT)
