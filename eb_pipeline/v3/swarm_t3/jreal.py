"""Order evidence J[r][a,b] (5,N,N) from 7 recordings (leave one out), from the shared int8 log-LR matrices. Same formula as real10.prep. -> /dev/shm/f_J_{m}_{s}.npy float16"""
import numpy as np,torch,time; torch.set_num_threads(1); torch.set_flush_denormal(True); N=2748;n4=4*N;t0=time.time(); I_=torch.arange(N)
SG={('mice2',4):1,('mice1',2):1,('mice1',1):-1,('mice1',4):-1,('mice2',2):-1,('mice1',3):1,('mice2',1):1,('mice2',3):1}
def ckq(k): q=torch.tensor(np.load(f'/home/user/work/exp_link/clk1/clk_{k[0]}_{k[1]}.npy')).float().view(n4,5,3).sum(2); return q if SG[k]>0 else q.flip(1)
HO=[('mice1',4),('mice2',4),('mice1',1),('mice2',1)]; J={h:torch.zeros(5,N,N,dtype=torch.float16) for h in HO}
def ev(l,Q):
    m=Q.view(N,4,5).sum(1).clamp(max=1)
    L=l[:n4,:n4]; T3=.04*(l[:n4,n4:].view(N,4,N).sum(1)+l[n4:,:n4].view(N,N,4).sum(2)+l[n4:,n4:].fill_diagonal_(0)); W0=Q.sum(0)
    u,v=torch.ones(n4,5),torch.ones(n4,5)
    for _ in range(4): u=W0/(L@(Q*v)).clamp(min=1e-3); v=W0/(L.T@(Q*u)).clamp(min=1e-3)
    wu,wv=Q*u,Q*v; o=[]
    for r in range(5):
        g=torch.cat([((L[4*a:4*a+1024]*wu[4*a:4*a+1024,r][:,None])*wv[:,r]).view(-1,4,N,4).sum((1,3)) for a in range(0,N,256)])
        o.append(torch.log((1-m[:,r][:,None]*m[:,r]).clamp(min=0)*T3/.36+g+1e-3))
    return o
if __name__=='__main__':
    for k in SG:
        M=np.load(f'/dev/shm/b_full_{k[0]}_{k[1]}.npy',mmap_mode='r'); l=torch.empty(5*N,5*N)
        for i in range(0,5*N,1000): l[i:i+1000]=torch.tensor(M[i:i+1000]).float().mul_(.1).exp_()
        del M; e=ev(l,ckq(k)); del l
        for h in HO:
            if h!=k:
                for r in range(5): J[h][r]+=e[r].half()
        print(k,f'{time.time()-t0:.0f}s',flush=True)
    for h in HO: J[h][:,I_,I_]=-9; np.save(f'/dev/shm/f_J_{h[0]}_{h[1]}.npy',J[h].numpy())
    for h in HO:
        j=J[h].float(); S=torch.logsumexp(j,0)-np.log(5); p=torch.sigmoid(S+np.log(5/N)); p.fill_diagonal_(0)
        for _ in range(8): p*=5/p.sum(1,keepdim=True); p*=5/p.sum(0,keepdim=True)
        R=p*torch.softmax(j,0); print(h,'sum p2 %.0f per round %.0f'%((p*p).sum(),(R*R).sum()),[(p>x).sum().item() for x in(.5,.9)],flush=True)
