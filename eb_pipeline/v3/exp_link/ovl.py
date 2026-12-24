"""Do neighbouring trials share identical spikes (interval < 250 ms) or is there a gap? For probable real neighbours i->j (weight w): coincidences spike_i(t)=spike_j(t-D), same unit, for every interval D; plus the interval seen by short-lag autocorrelation (gap test)."""
import numpy as np; R='/home/user/data/official/train/'
for m,U in(('mice1',134),('mice2',78)):
    for s in(1,3):
        d=np.load(R+f'{m}/session{s}.npz',allow_pickle=False); o=np.argsort(d['target'],kind='stable'); p=d['trial_ptr']; T=d['spike_samples']; Q=d['unit_index']; z=np.load(f'ol_{m}_{s}.npz'); i,j,w=z['i'],z['j'],z['w']; k=w>.5; i,j,w=i[k],j[k],w[k]
        k=(i<10992)&(j<10992); i,j,w=i[k],j[k],w[k]; rng=np.random.default_rng(0); H={}
        for lab,jj in(('neighbours',j),('reversed',None),('random',rng.permutation(j))):
            h=np.zeros(15001,int)
            for a,b in (zip(i,jj) if jj is not None else zip(j,i)):
                a,b=o[a],o[b]; ta,ua=T[p[a]:p[a+1]],Q[p[a]:p[a+1]]; tb,ub=T[p[b]:p[b+1]],Q[p[b]:p[b+1]]
                e=ua[:,None]==ub[None]; D=(ta[:,None]-tb[None])[e]; h+=np.bincount(D+7500,minlength=15001)   # D = interval that makes the two spikes the same one
            H[lab]=h
        n=len(i)
        for lab,h in H.items():
            x=h[7500:].astype(float); ov=(7500-np.arange(7501)); q=x/np.maximum(ov,1); b=np.convolve(x,np.ones(301)/301,'same'); zz=(x-b)/np.sqrt(b+1); r=slice(300,7490); top=np.argsort(-zz[r])[:3]+300; print(m,s,f'{lab:10s} pairs {n} sum w {w.sum():.0f} | strongest interval (samples): ',[(int(t),int(x[t]),round(float(b[t]),1),round(float(zz[t]),1)) for t in top],'| coincidences for overlap <1 ms (interval 7470-7499):',int(x[7470:7500].sum()),flush=True)
