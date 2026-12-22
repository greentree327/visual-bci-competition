import sys,glob,re; src=open('/home/user/work/exp_hb/comb.py').read().split("def V(arm")[0]; exec(src); base=hits(cf([P,H])[0])
for fn in sorted(glob.glob(f'L_{m}_*_*_*.npy'),key=lambda x:(x.split('_')[2],int(re.findall(r'(\d+)\.npy',x)[0]))):
    L=torch.tensor(np.load(fn).astype(np.float32)); a=hits(cf([L,H])[0]); C,w=cf([P,L,H]); d=hits(C)-base; print(fn,f'this+dec {a.mean():.4f} | v5+this+dec nll {nll(C):.3f} 1-1 {hits(C).mean():.4f} diff {d.mean():+.4f} +- {d.std()/2748**.5:.4f} w',[round(z,2) for z in w.tolist()],flush=True)
