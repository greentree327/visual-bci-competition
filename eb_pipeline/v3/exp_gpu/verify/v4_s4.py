# session-4-blind grid: recompute session-4 FEV over the 7x7 grid (shared readout) + 2748-way top-1, own code; compare with in-sample grid at the same cells.
import numpy as np, torch, sys
torch.set_num_threads(1); G='/home/user/work/exp_gpu/'; W='/home/user/work/'
for m in sys.argv[1:] or ('mice2','mice1'):
    for h in ('b5','w4'):
        z=np.load(W+f'exp_enc/zc/Z_{m}_{h}.npy')[3].astype(np.float32); y=z.mean(1); nv=z.var(1,ddof=1).mean(0)/4; sv=(y.var(0)-nv).sum()
        for name,p in (('exp_gpu s4blind',G+f's4blind_{m}.npz'),('exp_gpu s5in (in-sample, saw session 4)',G+f's5in_{m}.npz')):
            d=np.load(p); g=d[h+'_shift']
            for ro,lab in ((4,'shared'),(3,'session-4 readout')):
                fv=np.array([[1-(((g[i,j,ro].astype(np.float32)-y)**2).mean(0)-nv).sum()/sv for j in range(7)] for i in range(7)]); i,j=np.unravel_index(fv.argmax(),fv.shape)
                t=lambda a:(torch.cdist(torch.tensor(y),torch.tensor(a.astype(np.float32))).argmin(1)==torch.arange(2748)).float().mean().item()
                print(f'{m} {h} {name} [{lab}] FEV centre {fv[3,3]:.3f} best (dy,dx)=({i-3:+d},{j-3:+d}) {fv[i,j]:.3f} top1 centre {t(g[3,3,ro]):.3f} best {t(g[i,j,ro]):.3f}',flush=True)
                if ro==4 and 's4blind' in name: print(np.array2string(fv,precision=3))
            del g
