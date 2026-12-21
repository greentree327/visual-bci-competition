# verifier: within-fold proxy, repeat 3 of session s held out (M5 is repeat-3-blind -> clean): m5 vs gall vs gall+m5 (separate regressors). usage: v8_wfm5.py mouse s
import sys,os
sys.path.insert(0,'/home/user/work/exp_t3c')
from t3c import *
import p2util
torch.set_num_threads(1)
m=sys.argv[1]; s=int(sys.argv[2]); rep=3; VL=['w4','b5']
M5=cnn_mean([p2util.rawtag(t) for t in p2util.M5])[m]
import c3; c3.C3='/home/user/work/exp_t3c/verify/'; VER=c3.C3
keep=[np.arange(4)]*4; keep[s]=np.array([0,1,2])
d=np.load(f'/home/user/work/exp_t3c/gcf_{m}.npz'); gall=(d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
acc={}
for v in VL:
    Z,mu,sd=view_Z(m,v); x=Z[s][:,rep].reshape(2748,-1); K=krr_cf(m,v,keep,'v8'); os.remove(VER+f'tmp/krrcf_v8_{m}_{v}.npy')
    for nm,sep in (('m5',[M5]),('gall',[gall]),('gall+m5',[gall,M5])):
        LL=block_ll(m,s,keep,x,prior(m,v,keep,None,K,sep=sep),v); acc[nm]=acc.get(nm,0)+LL/len(VL)
for nm,L in acc.items(): print(m,s+1,'SET w4+b5',f'{nm:8s}',fmt(met_fold(L)),flush=True)
# FEV of the 4-trial means (b5)
Z=view_Z(m,'b5')[0].reshape(4,2748,4,-1); yb=Z.mean(2); fl=Z.var(2,ddof=1).mean((1,2))/4; tv=yb.var(1).mean(1)
for k,P in (('gcf',gall[1]),('M5',M5[1]),('gpu in_',np.load(f'/home/user/work/exp_gpu/in_{m}.npz')['b5_in']),('cnn2_cf',np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')['b5_cnn2_cf'])):
    mse=((yb-P)**2).mean((1,2)); print(m,'FEV of trial means',k,np.round(1-(mse-fl)/(tv-fl),3),'mean %.3f'%(1-(mse-fl)/(tv-fl)).mean(),flush=True)
