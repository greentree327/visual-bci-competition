# link: are Task-3 test rows linked across blocks (same char at the same row index / same id rank)?  overlap = mean_i sum_c P_a[i,c] P_b[j(i),c]
import sys,numpy as np,torch
torch.set_num_threads(1)
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
D=sys.argv[1]; P={}; ids={}
for m in ('mice1','mice2'):
    for s in (1,2,3,4):
        d=np.load(f'{D}/t3_{m}_{s}.npz'); P[m,s]=DC.sinkhorn_posterior(d['LL'],1.5).astype(np.float32); ids[m,s]=d['ids']
r=np.random.default_rng(0); ks=list(P)
print('ids head',{k:ids[k][:4].tolist() for k in ks[:3]}, 'ids sorted?',[bool((np.diff(ids[k])>0).all()) for k in ks])
for a,b in [(ks[0],ks[1]),(ks[0],ks[3]),(ks[1],ks[2]),(ks[0],ks[4]),(ks[4],ks[5]),(ks[3],ks[7])]:
    ra=np.argsort(ids[a]); rb=np.argsort(ids[b]); o_idx=(P[a]*P[b]).sum(1).mean(); o_rank=(P[a][ra]*P[b][rb]).sum(1).mean()
    o_rev=(P[a]*P[b][::-1]).sum(1).mean(); sh=[(P[a]*P[b][r.permutation(2748)]).sum(1).mean() for _ in range(20)]
    print(a,b,'same index %.5f  same id-rank %.5f  reversed %.5f | shuffled %.5f +- %.5f'%(o_idx,o_rank,o_rev,np.mean(sh),np.std(sh)),flush=True)
