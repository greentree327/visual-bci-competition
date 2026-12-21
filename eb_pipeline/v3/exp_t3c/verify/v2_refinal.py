# verifier: regenerate delivered LL from code with a FRESH KRR cache (verify/tmp), compare with the delivered files. usage: v2_refinal.py mouse
import sys,os
sys.path.insert(0,'/home/user/work/exp_t3c')
from t3c import *
import c3; c3.C3='/home/user/work/exp_t3c/verify/'; VER=c3.C3
torch.set_num_threads(1)
m=sys.argv[1]; ALL=[np.arange(4)]*4
d=np.load(f'/home/user/work/exp_t3c/gcf_{m}.npz'); assert (d['folds']==FOLDS).all() and d['covered'].all()
cnn=(d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
g=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz'); print(m,'gcf vs exp_gpu/pred cnn2_cf max abs diff  w4 %.4f b5 %.4f ; folds equal %s'%(np.abs(g['w4_cnn2_cf']-cnn[0]).max(),np.abs(g['b5_cnn2_cf']-cnn[1]).max(),bool((g['folds']==FOLDS).all())),flush=True)
LL=[0]*4; t0=time.time()
for v in DEFVIEWS:
    Z,mu,sd=view_Z(m,v); K=krr_cf(m,v,ALL,'vall'); Ko=np.load(f'/home/user/work/exp_t3c/tmp/krrcf_all_{m}_{v}.npy')
    print(m,v,'fresh KRR vs stream cache max abs diff %.2e'%np.abs(K-Ko).max(),flush=True)
    E=prior(m,v,ALL,None,K,sep=[cnn])
    for s in range(4):
        x=(vfeat(np.load(O+f't3_{m}_{s+1}.npz')['X'],v)-mu[s])/sd[s]; LL[s]=LL[s]+block_ll(m,s,ALL,x,E,v)/len(DEFVIEWS)
    import t3b as _T; _T._vz.clear(); os.remove(VER+f'tmp/krrcf_vall_{m}_{v}.npy'); print(m,'view',v,f'{time.time()-t0:.0f}s',flush=True)
for s in range(4):
    L=LL[s].numpy().astype(np.float32); D=np.load(f'/home/user/work/exp_t3c/t3_{m}_{s+1}.npz')['LL']
    print(m,s+1,'max abs LL diff vs delivered %.3e ; argmax agree %.4f'%(np.abs(L-D).max(),(L.argmax(1)==D.argmax(1)).mean()),flush=True)
