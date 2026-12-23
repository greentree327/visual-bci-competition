# Task 2: network-link run. Task 3: geometric mean of the linear-link run (v10a) and the network-link run (equal on held-out data), then one-to-one answers for the mean
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC; from scipy.optimize import linear_sum_assignment
E='/home/user/work/exp_link/'; G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100)
for m in('mice1','mice2'):
    z=np.load(E+f'real11_{m}_5.npz'); np.savez(f'real_{m}_5.npz',P=z['P'],crisp=z['crisp'])
    for s in(1,2,3,4):
        a,b=(np.load(E+f'{p}_{m}_{s}.npz')['P'] for p in('real','real11')); P=np.asarray(DC.sinkhorn_posterior(((np.log(np.maximum(a,1e-12))+np.log(np.maximum(b,1e-12)))/2).astype(np.float32),T=1.0)).astype(np.float32); P/=P.sum(1,keepdims=True); r,c=linear_sum_assignment(-(P@U.T).astype(np.float64)); o=np.empty(2748,int); o[r]=c; np.savez(f'real_{m}_{s}.npz',P=P,crisp=o); print(m,s,'mean max %.3f'%P.max(1).mean(),'changed vs v10a %.3f'%(o!=np.load(E+f'real_{m}_{s}.npz')['crisp']).mean(),flush=True)
