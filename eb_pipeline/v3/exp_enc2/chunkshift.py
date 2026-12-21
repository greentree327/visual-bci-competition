# preferred shift as a function of row index (time?) within each train session; held-out chars only, single trials
import sys; sys.path.insert(0,'/home/user/work/exp_enc')
from common import *
from shiftscan_util import subpix
sc=np.load('raw/scan_a48base_f0_s0.npz'); te=sc['te']; loc=-np.ones(2748,int); loc[te]=np.arange(len(te)); NCH=int(sys.argv[1]) if len(sys.argv)>1 else 6
for m in MICE:
    G=sc[f'te_{m}_b5'][:,:,4].astype(np.float32)   # 7,7,n,D shared readout
    G=G-G.mean(2,keepdims=True)
    st=np.load(OUT+f'zc/stat_{m}_b5.npz')
    for s in range(4):
        d=np.load(O+f'train_{m}_{s+1}.npz'); y=d['y']; keep=np.flatnonzero(loc[y]>=0)
        z=(feat(d['X'][keep],'b5')-st['mu'][s])/st['sd'][s]; z=z-z.mean(0); c=loc[y[keep]]; out=[]
        for ch in np.array_split(np.arange(len(keep)),NCH):
            M=np.array([[-((z[ch]-G[i,j][c[ch]])**2).mean() for j in range(7)] for i in range(7)])
            bi,sp=subpix(M); out.append(f'({sp[0]:+.1f},{sp[1]:+.1f})')
        print(m,f's{s+1}',' '.join(out),flush=True)
