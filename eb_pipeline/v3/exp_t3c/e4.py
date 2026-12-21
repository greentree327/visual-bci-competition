# e4: is the all-char (in-sample) rep-3-blind CNN better than cross-fitted CNNs on the held-out repeat?  per-dim MSE of single held-out trials
from c3 import *
r=np.load(C3+'raw/r3_f-1_s0.npz')
for m in MICE:
    U=MICE[m]
    for h in ('b5','w4'):
        Z=getZ(m,h); Pin=r[f'all_{m}_{h}']                       # in-sample, blind to repeat 3
        Pcf=np.zeros_like(Pin)
        for f in range(5):
            d=np.load(f'/home/user/work/exp_enc2/raw/p1_f{f}_s0.npz'); Pcf[:,d['te']]=d[f'te_{m}_{h}']     # cross-fitted over chars, saw all repeats of other chars
        P2=np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')[f'{h}_cnn2_cf']
        for s in range(4):
            x=Z[s][:,3]; yk=Z[s][:,:3].mean(1); o=[]
            for nm,P in (('in_r3blind',Pin[s]),('cf_1seed',Pcf[s]),('cf_2seed',P2[s])):
                # slope-calibrated (global) excess MSE on held-out trial: mse - 1 is -(explained var); on kept mean: mse - 1/3
                o.append(f'{nm}: rep3 {((x-P)**2).mean()-1:+.4f} kept3 {((yk-P)**2).mean()-1/3:+.4f}')
            print(m,h,s+1,' | '.join(o),flush=True)
