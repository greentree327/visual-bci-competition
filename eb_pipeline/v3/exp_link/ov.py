"""Compare order estimates p(a->b) by the held-out Task-2 NLL (session 4, neighbours known only via the v9 posterior). usage: ov.py MOUSE"""
src=open('t2o.py').read(); exec(src.split("C=rep('v9 blend',V)")[0]); from turbo import turbo; from clus import run; import time; t0=time.time()
b=None; C=rep('v9 blend',V); Q=post(C); Q=Q/Q.sum(1,keepdim=True); KK=[k for k in K if k!=(m,4)]
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p
def t(lab,p): x,y=ev(Q,p); rep(lab,V+[c0(x),c0(y)])
pri=np.log(5/N)
for a in(1.,1.3,1.6): t(f'pairs, S x {a}',norm(torch.sigmoid(S*a+pri)))
Lr=[ld(k) for k in KK]
for a in(1.3,1.6):
    S2=sum(torch.log(.36+.04*torch.cat([(l[4*i:4*(i+229)].float()*a).clamp(max=14).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,229)])) for l in Lr); t(f'pairs, link scores x {a}',norm(torch.sigmoid(S2+pri)))
for it in(1,3): S3,_=turbo(Lr,it,log=False,damp=.0); t(f'turbo {it}',norm(torch.sigmoid(S3+pri)))
BW=[];FW=[]
for l in Lr:
    f=torch.empty(4*N,N); b_=torch.empty(4*N,N)
    for i in range(0,4*N,2748): f[i:i+2748]=.2+.2*l[i:i+2748].float().clamp(max=12).exp().view(-1,N,4).sum(2); b_[i:i+2748]=.2+.2*l[:,i:i+2748].T.float().clamp(max=12).exp().view(-1,N,4).sum(2)
    FW.append(f.log()); BW.append(b_.log())
del Lr; rf=(2,1,0) if m=='mice1' else (3,2,1)
A,Cc=run(BW,FW,4,ref=rf); t('rounds model',norm((A.T+Cc)/2+1e-5)); t('rounds x pairs',norm(torch.sqrt((A.T+1e-5)*(Cc+1e-5)))); np.savez(f'ov_{m}.npz',A=A.numpy(),C=Cc.numpy(),S=S.numpy()); print(f'{time.time()-t0:.0f}s')
