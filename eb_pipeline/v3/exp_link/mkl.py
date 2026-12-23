# rewrite LRn_{mouse}_{session}.npy (training trials only, 4 per character) with the averaged link networks
import sys,numpy as np,torch; sys.argv=['full.py','none']; exec(open('full.py').read().split("KS=[(a,b_)")[0]); TS={'mice1':.8,'mice2':.9}
for mm in('mice1','mice2'):
    for s in(1,2,3,4): x=load(mm,s)[0]; l=links(cum(x),mm); o=np.load(f'LRn_{mm}_{s}.npy',mmap_mode='r'); assert o.shape==tuple(l.shape),(o.shape,l.shape); r=np.corrcoef(o[:400].astype(np.float32).ravel(),l[:400].float().numpy().ravel())[0,1]; del o; np.save(f'LRn_{mm}_{s}.npy',l.numpy()); print(mm,s,'correlation with the linear links %.3f'%r,flush=True); del l
