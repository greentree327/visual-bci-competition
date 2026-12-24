"""Continuity of every unit's mean rate across the trial boundary: extrapolated rate at 250 ms vs at 0 ms (no gap -> equal)."""
import numpy as np; R='/home/user/data/official/'
def rates(f,U,skip=None):
    d=np.load(f,allow_pickle=False); n=len(d['trial_ptr'])-1; h=np.zeros((U,100)); np.add.at(h,(d['unit_index'],d['spike_samples']//75),1); return h/n,n     # 2.5 ms bins
for m,U in(('mice1',134),('mice2',78)):
    for s in(1,2,3,4,5):
        f=R+(f'train/{m}/session{s}.npz' if s<5 else f'test/task2/{m}/session5.npz'); h,n=rates(f,U); a=h[:,-4:]@np.array([-.5,0,.5,1.]); b=h[:,:4]@np.array([1.,.5,0,-.5])   # line through 4 bins, value at the edge
        va=(h[:,-4:]@np.array([.25,0,.25,1.]))/n; vb=(h[:,:4]@np.array([1.,.25,0,.25]))/n; z=(b-a)/np.sqrt(va+vb+1e-12); pa=h.sum(0)
        lag=[]
        for g in range(-6,9):      # compare rate 'g' bins after the end (linear extrapolation is unsafe; use bins inside: end shifted back / start shifted on)
            x=h[:,-1-max(-g,0)] ; y=h[:,max(g,0)]; lag.append((g*2.5,round(float(((x-y)**2/(x+y+1e-9)*n).mean()),2)))
        print(m,s,'chi2 per unit, end vs start edge %.2f'%(z**2).mean(),'| population rate per 2.5 ms: last 6',pa[-6:].round(3).tolist(),'first 6',pa[:6].round(3).tolist(),flush=True); print('     mismatch by shift (ms):',lag)
