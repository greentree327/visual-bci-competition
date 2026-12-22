# Fair test: add a spikes->glyph decoder score to the REAL Task-3 proxy likelihood (six views, CNN+KRR prior, EB; repeat 3 held out).
import numpy as np, torch, torch.nn as nn, sys, glob
torch.set_num_threads(4); torch.manual_seed(0)
imgs=np.load('/home/user/data/official/train/pictures.npz')['images'].astype(np.float32)/255
G=torch.tensor(imgs.reshape(2748,-1)); G=G-G.mean(0)
U,S,V=torch.pca_lowrank(G,q=256,center=False,niter=4); T=(G@V); T=T/T.std()
rng=np.random.default_rng(0); half=torch.tensor(rng.permutation(2748)%2==0); ar=torch.arange(2748)
def top1(s,mask): return (s[mask].argmax(1)==ar[mask]).float().mean().item()
def nll(s,mask): return -torch.log_softmax(s,1)[ar,ar][mask].mean().item()
def train_dec(X,Y,ep=40):
    net=nn.Sequential(nn.Linear(X.shape[1],1024),nn.GELU(),nn.Dropout(.3),nn.Linear(1024,1024),nn.GELU(),nn.Dropout(.3),nn.Linear(1024,256))
    opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=ep*((len(X)+255)//256))
    for e in range(ep):
        net.train(); p=torch.randperm(len(X))
        for i in range(0,len(X),256):
            b=p[i:i+256]; out=net(X[b]+.1*torch.randn(len(b),X.shape[1]))
            loss=nn.functional.cross_entropy(out@T.T*(8/256),Y[b])+((out-T[Y[b]])**2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()
lab=ar.repeat_interleave(3)
for m in ('mice1','mice2'):
    Z=torch.tensor(np.load(f'/home/user/work/exp_enc/zc/Z_{m}_b5.npy'))
    for s in (0,3):
        LL=torch.tensor(np.load(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{m}_{s}_i-*_v6.npy')[0])).float()
        x=Z[s,:,3]; D=Z.shape[-1]
        res=[f"pipeline top1 {top1(LL,~half):.4f} nll {nll(LL,~half):.3f}"]
        for name,X,Y in (('own',Z[s,:,:3].reshape(-1,D),lab),('all4',torch.cat([Z[k,:,:3].reshape(-1,D) for k in range(4)]),lab.repeat(4))):
            net=train_dec(X,Y)
            with torch.no_grad(): o=net(x)
            B=-torch.cdist(o,T)**2
            bb=min(((nll(LL+w*B,half),w) for w in (0,.003,.01,.03,.1,.3,1,3)))
            C=LL+bb[1]*B
            res.append(f"decoder_{name} alone {top1(B,~half):.4f} | combined w={bb[1]} top1 {top1(C,~half):.4f} nll {nll(C,~half):.3f}")
        print(m,'s%d'%(s+1),' || '.join(res),flush=True)
