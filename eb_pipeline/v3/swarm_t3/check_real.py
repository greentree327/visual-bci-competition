"""sanity of the 8 real files: rows/cols, finite, evidence at confident v9 answers against permuted answers, agreement of rows with the session"""
import numpy as np,os
for m in('mice1','mice2'):
    for s in(1,2,3,4):
        f=f'/dev/shm/f_t3real_{m}_{s}.npz'
        if not os.path.exists(f): print(m,s,'missing'); continue
        z=np.load(f); P=np.load(f'/home/user/work/exp_ord2/PT3_{m}_{s-1}.npy').astype(np.float32); a=P.argmax(1); c=P.max(1); q=np.random.default_rng(0).permutation(2748); o=[]
        for k in('E','Eb'):
            E=z[k].astype(np.float32); assert E.shape==(2748,2748) and np.isfinite(E).all(); E=E-E.mean(1,keepdims=True); i=np.arange(2748); w=P; o.append('%s: v9 posterior-weighted %.2f (rows shuffled %.2f), conf>.5 %.2f [%d], max %.1f'%(k,(P*E).sum(1).mean(),(P*E[q]).sum(1).mean(),E[i,a][c>.5].mean(),(c>.5).sum(),E.max(1).mean()))
        print(m,s,' | '.join(o),flush=True)
