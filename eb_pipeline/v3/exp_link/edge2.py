import numpy as np; from math import lgamma; R='/home/user/data/official/'
for m in('mice1','mice2'):
    for f in('train/%s/session1.npz','train/%s/session2.npz','train/%s/session3.npz','train/%s/session4.npz','test/task1/%s/session1.npz','test/task3/%s/session1.npz','test/task2/%s/session5.npz'):
        d=np.load(R+f%m,allow_pickle=False); t=d['spike_samples']; p=d['trial_ptr']; n=len(p)-1; tr=np.repeat(np.arange(n),np.diff(p)); c=lambda a,b:np.bincount(tr[(t>=a)&(t<b)],minlength=n); e=c(7420,7500); z=[(c(a,a+80)==0).mean() for a in(3000,5000,6500,7000,7200,7300)]
        ctl=c(7300,7380); print(f%m,'share of trials with no spike in 80 samples: end %.4f, elsewhere %.4f-%.4f | mean count end %.3f elsewhere %.3f'%((e==0).mean(),min(z),max(z),e.mean(),ctl.mean()),'| hist end',np.bincount(e,minlength=9)[:9].tolist(),'hist control',np.bincount(ctl,minlength=9)[:9].tolist())
