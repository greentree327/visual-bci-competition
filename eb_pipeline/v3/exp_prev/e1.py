# what happens at the 250 ms boundary? training data only: window length, spike density at both edges, and whether edge spikes could be shared by neighbouring windows
import numpy as np
np.set_printoptions(linewidth=200,precision=3,suppress=True)
for m in ('mice1','mice2'):
    for s in (1,2,3,4):
        d=np.load(f'/home/user/data/official/train/{m}/session{s}.npz',allow_pickle=False); t=d['spike_samples'].astype(np.int64); u=d['unit_index'].astype(np.int64); p=d['trial_ptr']; n=len(p)-1
        tr=np.repeat(np.arange(n),np.diff(p)); print(m,s,'trials',n,'min/max sample',t.min(),t.max(),'spikes per sample overall %.1f'%(len(t)/7500),'| first 8 samples',np.bincount(t[t<8],minlength=8),'| last 8',np.bincount(t[t>=7492]-7492,minlength=8)[:12])
        nu=u.max()+1
        # does a trial with an edge spike of unit k at sample 7500-a have a partner starting with unit k at sample b (offset a+b constant)? compare the pair-offset histogram with that of shifted units
        for w in (30,):
            L=t>=t.max()+1-w; F=t<w; cl=np.zeros((nu,w)); cf=np.zeros((nu,w)); np.add.at(cl,(u[L],t.max()-t[L]),1); np.add.at(cf,(u[F],t[F]),1)
            rate=np.bincount(u,minlength=nu)/7500; print('   edge rate / mean rate: last 30 %.3f first 30 %.3f'%(cl.sum()/(rate.sum()*w),cf.sum()/(rate.sum()*w)))
        # refractory gap inside a window, for scale
        o=np.lexsort((t,u,tr)); dt=np.diff(t[o]); same=(np.diff(u[o])==0)&(np.diff(tr[o])==0); q=dt[same]; print('   same-unit intervals: count',len(q),'under 1 ms %.4f, 1-2 ms %.4f, 2-4 ms %.4f, 4-10 ms %.4f'%tuple(((q>=a)&(q<b)).mean() for a,b in((0,30),(30,60),(60,120),(120,300))))
