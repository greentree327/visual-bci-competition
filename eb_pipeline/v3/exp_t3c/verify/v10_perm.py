# verifier (round 2): row-permutation control of the REAL path. usage: v10_perm.py mouse s(0-based)
import sys,os
sys.path.insert(0,'/home/user/work/exp_t3c')
from t3c import *
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
torch.set_num_threads(2)
m=sys.argv[1]; s=int(sys.argv[2]); ALL=[np.arange(4)]*4
d=np.load(f'/home/user/work/exp_t3c/gcf_{m}.npz'); cnn=(d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
p=np.random.default_rng(2024+s).permutation(2748); X=np.load(O+f't3_{m}_{s+1}.npz')['X'][p]; LL=0
for v in DEFVIEWS:
    Z,mu,sd=view_Z(m,v); E=prior(m,v,ALL,None,krr_cf(m,v,ALL,'all'),sep=[cnn]); x=(vfeat(X,v)-mu[s])/sd[s]; LL=LL+block_ll(m,s,ALL,x,E,v)/len(DEFVIEWS)
    import t3b as _T; _T._vz.clear()
L=LL.numpy().astype(np.float32); D=np.load(f'/home/user/work/exp_t3c/t3_{m}_{s+1}.npz'); G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128
a=DC.decide(L,G,mode='mbr_hung',T=1.5)['assign']
print(m,s+1,'permuted-rows LL vs delivered LL[perm]: max abs diff %.3e ; vs delivered LL unpermuted (should be large) %.3e'%(np.abs(L-D['LL'][p]).max(),np.abs(L-D['LL']).max()))
print(m,s+1,'mbr_hung(permuted) == delivered assign[perm]: %.4f ; == delivered assign unpermuted (chance): %.4f ; frac perm fixed points %.4f'%((a==D['assign'][p]).mean(),(a==D['assign']).mean(),(p==np.arange(2748)).mean()),flush=True)
