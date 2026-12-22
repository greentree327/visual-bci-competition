import numpy as np, torch, sys
torch.set_num_threads(2); ar=torch.arange(2748); D='/home/user/work/exp_dec/dl/t2final/'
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
    d=np.load(f'/home/user/work/exp_t2c/proxy_{m}_s4_gpu_2v.npz'); truth=d['truth']; inv=np.argsort(truth); LL=torch.tensor(d['LL'].astype(np.float32)[inv]); LL=LL-LL.max(1,keepdim=True).values
    print(m,'pipeline top1 %.4f sink %.4f'%(top1(LL),sink(LL/1.5)),flush=True)
    H=torch.tensor(np.load(D+f'Hp_{m}.npy',allow_pickle=False)).float()
    for k,nm in enumerate(('fit','mean','known')):
        C,w=cf([LL,H[k]]); print(f'  {nm:5s} decoder {top1(H[k]):.4f} | combined top1 {top1(C):.4f} nll {nll(C):.3f} sink {sink(C):.4f} w={w[0]:.2f},{w[1]:.2f}',flush=True)
