import torch,sys,numpy as np
f=sys.argv[1]; d=torch.load(f,weights_only=True); A,B=d['tot']['mice1'].float(),d['tot']['mice2'].float(); N=2748; P=A.shape[1]
def dc(E): E=E.clone(); n=torch.arange(N); E[n,n]=E.mean(); E-=E.mean(1,keepdim=True); E-=E.mean(0,keepdim=True); E[n,n]=-9; return E
A,B=dc(A),dc(B); g=torch.Generator().manual_seed(0); r=lambda E:E.argsort(1,descending=True).argsort(1)
ra,rb=r(A),r(B)
for k in(1,5,20):
    t=A.topk(k,1).indices; o=[]
    for j in range(7):
        q=torch.arange(N) if j==0 else torch.randperm(N,generator=g); o.append((torch.gather(rb[q],1,t)<20).float().mean().item())
    print(f,'mice1 top-%d candidates that are in the mice2 top 20: %.4f | scrambled %.4f +- %.4f | chance %.4f'%(k,o[0],np.mean(o[1:]),np.std(o[1:]),20/P))
S=A+B; v=S.topk(8,1).values; print('largest combined evidence, quantiles 50/90/99/max:',[round(x,2) for x in torch.quantile(v[:,0],torch.tensor([.5,.9,.99,1.])).tolist()],'needed for certainty about',round(np.log(P/5)+2.5,1))
