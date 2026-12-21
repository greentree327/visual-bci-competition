# chk: repeat-3-blindness test of the in-sample models. c_r = mean over dims/chars of (P-mean_c P) * (Z_r - mean of the other repeats).
# all-repeat model: all four ~0 ; repeat-3-blind model: c_0..2 = +a/9, c_3 = -a/3 (a = memorised noise fraction).
from t3c import *
import p2util
tags=p2util.M5+['enc3:all_a48_0']
Zs={m:view_Z(m,'b5')[0].reshape(4,2748,4,-1) for m in MICE}
for t in tags:
    d=p2util.rawtag(t)
    for m in MICE:
        P=d[m][1]; Z=Zs[m]; o=[]
        for r in range(4):
            oth=[k for k in range(4) if k!=r]; n=Z[:,:,r]-Z[:,:,oth].mean(2); o.append(float(((P-P.mean(1,keepdims=True))*n).mean()))
        print(f'{t:22s} {m} c_r x1e3:',' '.join(f'{1e3*x:+.2f}' for x in o),flush=True)
