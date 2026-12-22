# Task-2-style proxy (session 4 unseen): combine decoder scores H (rows = glyph order) with the exp_t2c proxy pipeline LL.
import numpy as np, torch, sys, glob
torch.set_num_threads(2); U='/root/.claude/uploads/a37868db-8389-5428-b0c4-a9b673baded4/'; ar=torch.arange(2748)
half=torch.tensor(np.random.default_rng(0).permutation(2748)%2==0)
def fit(ms,mask):
    p=torch.zeros(len(ms),requires_grad=True); opt=torch.optim.LBFGS([p],lr=.5,max_iter=60,line_search_fn='strong_wolfe'); idx=ar[mask]; mm=[m[mask] for m in ms]
    def cl():
        opt.zero_grad(); l=-torch.log_softmax(sum(p[i].exp()*mm[i] for i in range(len(mm))),1)[torch.arange(len(idx)),idx].mean(); l.backward(); return l
    opt.step(cl); return p.detach().exp()
def cf(ms):
    out=torch.zeros(2748,2748); ws=[]
    for mk in (half,~half):
        w=fit(ms,~mk); out[mk]=sum(w[i]*ms[i][mk] for i in range(len(ms))); ws.append(w)
    return out,torch.stack(ws).mean(0)
def sink(s,it=100):
    L=torch.log_softmax(s.double(),1)
    for _ in range(it): L=L-torch.logsumexp(L,0,keepdim=True); L=L-torch.logsumexp(L,1,keepdim=True)
    return (L.argmax(1)==ar).float().mean().item()
top1=lambda s:(s.argmax(1)==ar).float().mean().item(); nll=lambda s:-torch.log_softmax(s,1)[ar,ar].mean().item()
for m in ('mice1','mice2'):
    d=np.load(f'exp_t2c/proxy_{m}_s4_gpu_2v.npz'); 
    if m=='mice1': print({k:d[k].shape for k in d.files})
    LL=d['LL'].astype(np.float32); truth=d['truth'] if 'truth' in d.files else d['perm']
    inv=np.argsort(truth); LL=torch.tensor(LL[inv]); assert (truth[inv]==np.arange(2748)).all()
    LL=LL-LL.max(1,keepdim=True).values; P,_=cf([LL])
    print(m,'pipeline top1 %.4f nll %.3f sink %.4f | T-tuned nll %.3f'%(top1(LL),nll(LL),sink(LL/1.5),nll(P)),flush=True)
    for g in ('t2A2','t2A','t2all'):
        H=torch.tensor(np.load(glob.glob(U+f'*-H_{g}_{m}.npy')[0])).float()
        for k,nm in ((0,'fit'),(1,'known')):
            D,_=cf([H[k]]); C,w=cf([LL,H[k]])
            print(f'  {g} {nm:5s} decoder {top1(H[k]):.4f}/{nll(D):.3f} sink {sink(D):.4f} | combined {top1(C):.4f}/{nll(C):.3f} sink {sink(C):.4f} w={w[0]:.2f},{w[1]:.2f}',flush=True)
