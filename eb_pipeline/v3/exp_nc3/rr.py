# learned re-ranker over the blend's sinkhorn posterior (held-out session 4), 5-fold cross-fitted over characters=rows. usage: rr.py MOUSE
import sys; m=sys.argv[1]; sys.argv=['c2n.py',m]
src=open('/home/user/work/exp_gaze/c2n.py').read(); exec(src.split("\nA={")[0]); import torch.nn.functional as F
ms=[g,H,N2,N1,P]; C,w=cf([g,H,N2]); K=64; ar=torch.arange(2748)
def dec(S): a=DC.decide(S.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; return o
b=dec(C); print(m,'fixed weights nll %.4f OCF %.2f'%(nll(C),b.mean()),flush=True)
def sk(L):
    L=torch.log_softmax(L.double(),1)
    for _ in range(30): L=L-torch.logsumexp(L,0,keepdim=True); L=L-torch.logsumexp(L,1,keepdim=True)
    return L.float()
S=sk(C); ls=[torch.log_softmax(x*k,1) for x,k in zip(ms,(1,1,.4,.4,1))]; lc=[torch.log_softmax(x*k,0) for x,k in zip(ms,(1,1,.4,.4,1))]
ink=torch.tensor(G.reshape(2748,-1).sum(1).astype(np.float32)); ink=((ink-ink.mean())/ink.std())[None].expand(2748,-1)
Fe=torch.stack([S,torch.log_softmax(C,1),torch.log_softmax(C,0)]+ls+lc+[ink],2).clamp(min=-25)/5; top=S.topk(K,1).indices; X=torch.gather(Fe,1,top[:,:,None].expand(-1,-1,Fe.shape[2])); base=torch.gather(S,1,top); y=(top==ar[:,None]); has=y.any(1)
for wd,hid,ep in((1e-2,16,150),(1e-1,32,150),(1e-2,0,300)):
    out=S.clone()
    for f in range(5):
        te=ar%5==f; tr=~te&has; q=0
        for sd in range(3):
            torch.manual_seed(sd); d=X.shape[2]; net=torch.nn.Linear(d,1) if hid==0 else torch.nn.Sequential(torch.nn.Linear(d,hid),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(hid,1)); l=net if hid==0 else net[3]; torch.nn.init.zeros_(l.weight); torch.nn.init.zeros_(l.bias); op=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=wd); n=tr.nonzero()[:,0]
            for e in range(ep):
                for j in n[torch.randperm(len(n))].split(256): L=torch.log_softmax(base[j]+net(X[j])[...,0],1); loss=-(L*y[j]).sum(1).mean(); op.zero_grad(); loss.backward(); op.step()
            net.eval()
            with torch.no_grad(): q=q+net(X[te])[...,0]/3
        r=out[te]; r.scatter_(1,top[te],base[te]+q); out[te]=r
    o=dec(out); print(m,f'reranker hid {hid} wd {wd}: nll {nll(out):.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f})',flush=True)
