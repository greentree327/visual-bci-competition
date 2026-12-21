# mem: how closely do the priors fit the 4-trial means they will be shrunk towards?  mse = mean (ybar4 - P)^2 over chars/dims (b5, z units);
# noise floor of ybar4 = mean within-char variance / 4.  explained = 1 - (mse - floor)/(var(ybar4) - floor)  ("FEV"; >1 = fits trial noise)
from t3c import *
import p2util
GP='/home/user/work/exp_gpu/dl/'
for m in MICE:
    Z=view_Z(m,'b5')[0].reshape(4,2748,4,-1); yb=Z.mean(2); fl=Z.var(2,ddof=1).mean((1,2))/4; tv=yb.var(1).mean(1)
    S={'enc2 cnn2_cf (2 seeds)':np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')['b5_cnn2_cf'],
       'gpu cf_all (40)':np.load(GP+f'siclink-enc-cf/cf_all_{m}.npz')['b5_own'].astype(np.float32),
       'cpu in-sample rep3-blind M5':cnn_mean([p2util.rawtag(t) for t in p2util.M5])[m][1],
       'cpu in-sample enc3 in_ (all reps)':np.load(f'/home/user/work/exp_enc3/in_{m}.npz')['b5_in'],
       'gpu in-sample all_a48 (10x120ep)':np.load(GP+f'siclink-enc-all/all_a48_{m}.npz')['b5_own'].astype(np.float32),
       'gpu in-sample all_b64 (10x60ep)':np.load(GP+f'siclink-enc-all/all_b64_{m}.npz')['b5_own'].astype(np.float32),
       'gpu in-sample all_all (20)':np.load(GP+f'siclink-enc-all/all_all_{m}.npz')['b5_own'].astype(np.float32)}
    for k,P in S.items():
        mse=((yb-P)**2).mean((1,2)); fev=1-(mse-fl)/(tv-fl)
        print(m,f'{k:36s} FEV per session',np.round(fev,3),'mean %.3f'%fev.mean(),flush=True)
