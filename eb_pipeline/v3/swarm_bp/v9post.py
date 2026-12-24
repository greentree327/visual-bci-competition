"""Order-free Task-2 posteriors (v9 blend), groups x characters."""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
cc=lambda L:L-L.max(1,keepdims=True); GK={'mice1':'g1.5s','mice2':'g1'}; WB={'mice1':(.4379,.1332,.3654),'mice2':(.4868,.1934,.2443)}
for mm in('mice1','mice2'):
    w=WB[mm]; C=w[0]*cc(np.load(f'/home/user/work/exp_gaze/P_{mm}_4.npz')[GK[mm]].astype(np.float32))+w[1]*cc(np.asarray(np.load(f'/home/user/work/exp_dec/dl/t2final/H5_{mm}.npy',allow_pickle=False)[0]))+w[2]*cc(np.load(f'/home/user/work/exp_nc/dl/N_real_{mm}.npz',allow_pickle=False)['T2_gaze'].astype(np.float32))
    P=np.asarray(DC.sinkhorn_posterior(C.astype(np.float32),T=1.0)); P=P/P.sum(1,keepdims=True); np.savez(f'/dev/shm/b_v9_{mm}.npz',P=P.astype(np.float32)); print(mm,P.max(1).mean())
