"""Latency version: per-trial onset shift from the derivative of the character's response (other repeats + other sessions), 5-ms bins. If one image of each sync pair is shifted, shifts of consecutive trials are anti-correlated and trials two apart agree. Also the late-window shift."""
import numpy as np; from data import *; N=2748; ed=np.arange(20,251,5)
from scipy.ndimage import gaussian_filter1d as gf
for m in('mice1','mice2'):
    M={}
    for s in(1,2,3,4):
        c=cum(load(m,s)[0]); M[s]=np.stack([c[...,b]-c[...,a] for a,b in zip(ed[:-1],ed[1:])],-1).astype(np.float32).reshape(N,4,-1,len(ed)-1); del c
    tot=sum(M[s].sum(1) for s in M)
    for s in M:
        x=M[s]; U=x.shape[2]; oth=(tot-x.sum(1))/12; pop=oth.mean(0); mu=.6*oth+.4*pop; mu=gf(mu,1.2,axis=-1)+.004; d=-np.gradient(mu,5.,axis=-1); g=(x.mean((1,),keepdims=True)+.004)/(oth[:,None]+.004)  # rate change per ms of later onset
        out={}
        for nm,(a,b) in dict(early=(4,20),all=(0,46)).items():
            F=(d[...,a:b]**2/mu[...,a:b]).sum((1,2)); lam=mu[:,None,:,a:b]; r=(x[...,a:b]-lam); t=((r*(d/mu)[:,None,:,a:b]).sum((2,3)))/F[:,None]; t=t-t.mean(1,keepdims=True); out[nm]=(t.reshape(-1),F)
        z=np.load(f'ol_{m}_{s}.npz'); i,j,w=z['i'],z['j'],z['w']; k=(w>.3)&(i<4*N)&(j<4*N); i,j=i[k],j[k]
        for nm,(t,F) in out.items():
            q=np.clip(t,*np.percentile(t,[1,99])); q=q/q.std(); real=(q[i]*q[j]).mean(); ctl=np.mean([(q[i]*q[j//4*4+(j%4+o)%4]).mean() for o in(1,2,3)]); ex=((t**2).mean()**.5,(4/3*0+1)*(.75/F.mean())**.5); print(m,s,f'{nm:5s} shift sd {t.std():.2f} ms (counting noise alone about {np.sqrt((.75/F).mean()):.2f}) | corr with next trial {real:+.3f} other repeat {ctl:+.3f} se {len(i)**-.5:.3f} | kurtosis {((q**4).mean()-3):+.2f}',flush=True)
