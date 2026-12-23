"""Grow chains of consecutive characters. In every recording a round uses one trial per character (4 recorded + 1 unseen)."""
import numpy as np,torch,sys; N=2748; n=4*N; K=[(m,s) for m in('mice1','mice2') for s in(1,2,3,4)]; pri=np.log(5/N)
def loadL(names=None): return [torch.tensor(np.load(f'LRn_{m}_{s}.npy')) for m,s in K]
def fold(L):   # FW[d][trial,c]=.2+.2*sum_k LR(trial->k of c); BW[d][trial,a]
    FW,BW=[],[]
    for l in L:
        f=torch.empty(n,N); b=torch.empty(n,N)
        for i in range(0,n,1374*2): f[i:i+2748]=.2+.2*l[i:i+2748].float().clamp(max=12).exp().view(-1,N,4).sum(2)
        for i in range(0,n,2748): b[i:i+2748]=.2+.2*l[:,i:i+2748].T.float().clamp(max=12).exp().view(-1,N,4).sum(2)
        FW.append(f.log()); BW.append(b.log())
    return FW,BW
def M5(l,a,b):  # 5x5 transition for char a -> char b
    m=torch.ones(5,5); m[:4,:4]=l[4*a:4*a+4,4*b:4*b+4].float().clamp(max=12).exp(); return m
def step(al,FW,b,scr=None):  # al: per recording distribution over the 5 trials of end character b -> log evidence for every next character
    S=torch.zeros(N)
    for d,f in enumerate(FW):
        g=(f[4*b:4*b+4].exp()*al[d][:4,None]).sum(0)+al[d][4]; g=g.log(); S+=g if scr is None else g[scr[d]]
    return S
if __name__=='__main__':
    torch.set_num_threads(4); L=loadL(); FW,BW=fold(L); S=torch.tensor(np.load('S8n.npy')); P=torch.sigmoid(S+pri); P.fill_diagonal_(0); a,b=torch.where(P>.97); g=torch.Generator().manual_seed(2); scr=[torch.randperm(N,generator=g) for _ in L]
    for nm,ss in(('real',None),('scrambled',scr)):
        out=[]
        for x,y in zip(a.tolist(),b.tolist()):
            al=[];be=[]
            for l in L: m=M5(l,x,y); al.append(m.sum(0)/m.sum()); be.append(m.sum(1)/m.sum())
            for v,F_,e in((al,FW,y),(be,BW,x)):
                q=step(v,F_,e,ss); q[[x,y]]=-99; p=torch.softmax(torch.cat([q,torch.tensor([np.log(N*.05)])]),0)[:N]; out.append((p.max().item(),p.argmax().item()))
        o=np.array([v[0] for v in out]); print(nm,'extensions tried',len(o),'with posterior >.5/.9/.99/.999:',[(o>t).sum() for t in(.5,.9,.99,.999)],flush=True)
