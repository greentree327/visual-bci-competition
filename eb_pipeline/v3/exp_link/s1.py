import numpy as np,torch; from turbo import turbo,N; torch.set_num_threads(4); K=[(m,s) for m in('mice1','mice2') for s in(1,2,3,4)]; L=[torch.tensor(np.load(f'LRn_{m}_{s}.npy')) for m,s in K]; n=4*N
blk=lambda l:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,687)])
A=[torch.log(.36+.04*blk(l)) for l in L]; [a.fill_diagonal_(0) for a in A]; S=sum(A); np.save('S8n.npy',S.numpy()); pri=np.log(5/N); P=torch.sigmoid(S+pri); g=torch.Generator().manual_seed(1); Sn=0
for a in A: p=torch.randperm(N,generator=g); Sn=Sn+a[p][:,p]
Pn=torch.sigmoid(Sn+pri); print('independent sum: links >.5/.9/.99/.999 real',[(P>t).sum().item() for t in(.5,.9,.99,.999)],'scrambled',[(Pn>t).sum().item() for t in(.5,.9,.99,.999)])
a,b=torch.where(P>.97); print('strong links',len(a)); cnt=np.zeros(5)
for l in L[:4]:
    for i,j in zip(a.tolist(),b.tolist()): q=l[4*i:4*i+4][:,4*j:4*j+4].float(); hit=(q>4); cnt[min(int(torch.linalg.matrix_rank(hit.float())),4)]+=1
print('mice1: number of separate trial pairs linked per strong character pair and day (0..4):',cnt/cnt.sum())
dd=(b-a).numpy(); print('index difference of linked characters: |d|<20 share %.3f'%(abs(dd)<20).mean(),np.sort(dd)[::max(len(dd)//12,1)])
turbo(L,5)
