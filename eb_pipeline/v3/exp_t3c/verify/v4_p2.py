# verifier: honest 2748-way hold-out-repeat-3 proxy (repeat 3 excluded in ALL sessions from CNN targets, KRR, re-stack, EB).
# usage: v4_p2.py mouse s [views]   variants: kh (KRR + EB-h), i (M5 mean + KRR), g (exp_gpu rep3blind 8-model mean + KRR), ig (both, separate regressors)
import sys,os
sys.path.insert(0,'/home/user/work/exp_t3c')
from t3c import *
import p2util
torch.set_num_threads(1)
m=sys.argv[1]; s=int(sys.argv[2]); VL=sys.argv[3].split(',') if len(sys.argv)>3 else ['w4','b5']; rep=3; K3=[np.array([0,1,2])]*4
M5=cnn_mean([p2util.rawtag(t) for t in p2util.M5])[m]
import c3; c3.C3='/home/user/work/exp_t3c/verify/'; VER=c3.C3
g=np.load(f'/home/user/work/exp_gpu/rep3blind_{m}.npz'); assert int(g['heldout_repeat'])==3; GP=(g['w4_in'],g['b5_in'])
def mymet(LL,tr=None):
    LL=LL.numpy(); n=len(LL); tr=np.arange(n) if tr is None else tr; tl=LL[np.arange(n),tr]; rk=(LL>tl[:,None]).sum(1); best=1e9
    for T in (1,1.5,2,3):
        q=LL/T; q=q-q.max(1,keepdims=True); lp=q-np.log(np.exp(q).sum(1,keepdims=True)); best=min(best,-lp[np.arange(n),tr].mean())
    return 'top1 %.4f top20 %.4f nll %.4f'%((rk==0).mean(),(rk<20).mean(),best)
acc={}
for v in VL:
    Z,mu,sd=view_Z(m,v); x=Z[s][:,rep].reshape(2748,-1); K=krr_cf(m,v,K3,'vr3'); os.remove(VER+f'tmp/krrcf_vr3_{m}_{v}.npy')
    for nm,cn,sep in (('kh',None,None),('i',M5,None),('g',GP,None),('ig',None,[M5,GP])):
        E=prior(m,v,K3,cn,K,sep=sep); LL=block_ll(m,s,K3,x,E,v); acc[nm]=acc.get(nm,0)+LL/len(VL); print(m,s+1,v,f'{nm:3s}',mymet(LL),flush=True)
    import t3b as _T; _T._vz.clear()
for nm,L in acc.items():
    print(m,s+1,'SET','+'.join(VL),f'{nm:3s}',mymet(L),flush=True); np.save(VER+f'tmp/p2_{m}_{s}_{nm}_{"".join(VL)}.npy',L.numpy().astype(np.float32))
print(m,s+1,'SET wrong-truth control i',mymet(acc['i'],np.random.default_rng(3).permutation(2748)),flush=True)
