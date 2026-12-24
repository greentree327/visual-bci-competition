import numpy as np; R='/home/user/data/official/'
for m,U in(('mice1',134),('mice2',78)):
    for f in('train/%s/session1.npz','train/%s/session4.npz','test/task1/%s/session1.npz','test/task3/%s/session1.npz','test/task2/%s/session5.npz'):
        d=np.load(R+f%m,allow_pickle=False); t=d['spike_samples']; n=len(d['trial_ptr'])-1; h=np.bincount(t,minlength=7500)/n; b=h[7000:7400].mean(); print(f%m,'trials',n,'relative rate per 10 samples, last 150:',(h[7350:].reshape(15,10).mean(1)/b).round(2).tolist(),'first 50:',(h[:50].reshape(5,10).mean(1)/b).round(2).tolist())
        if 'session1' in f and 'train' in f:
            print('   last 40 samples:',(h[7460:]/b).round(2).tolist())
            ptr=d['trial_ptr']; last=np.array([t[ptr[i]:ptr[i+1]].max() if ptr[i+1]>ptr[i] else -1 for i in range(n)]); print('   latest spike per trial: quantiles',np.quantile(last,[.01,.1,.5,.9,.99]).tolist(),'max',last.max())
            u=d['unit_index']; e=t>=7470; r=np.bincount(u[e],minlength=U)/np.maximum(np.bincount(u[(t>=6900)&(t<7440)],minlength=U)/18,1e-9); print('   per unit ratio last 30 samples: quantiles',np.quantile(r[np.bincount(u,minlength=U)>20000],[0,.1,.25,.5,.75,.9,1]).round(2).tolist())
