# verifier: where does the real T3 test trial sit relative to the 4 train repeats (label-free, unit mean rates only)?
import numpy as np
O='/home/user/work/cache/'
for m,U in (('mice1',134),('mice2',78)):
    for s in range(1,5):
        d=np.load(O+f'train_{m}_{s}.npz'); o=np.argsort(d['y'],kind='stable'); X=d['X'][o].reshape(2748,4,U,50).sum(-1).astype(np.float64)
        t=np.load(O+f't3_{m}_{s}.npz')['X'].sum(-1).astype(np.float64); mr=X.mean(0); mt=t.mean(0); sd=X.reshape(-1,U).std(0)+1e-9
        D=np.zeros((5,5)); V=list(mr)+[mt]
        for i in range(5):
            for j in range(5): D[i,j]=np.sqrt((((V[i]-V[j])/sd)**2).mean())
        print(m,s,'rms z-distance of unit mean rates: test vs rep0..3:',np.round(D[4,:4],3),'| rep3 vs rep0..2:',np.round(D[3,:3],3),'| rep0 vs rep1,2:',np.round(D[0,1:3],3),'| grand rate train %.3f test %.3f'%(mr.mean(),mt.mean()),flush=True)
