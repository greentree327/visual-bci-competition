import sys; sys.argv=['x']; exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0])
for m,s in(('mice1',3),('mice2',3)):
    H_=torch.tensor(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[1].astype(np.float32)); f=lambda a:c0(torch.tensor(a.astype(np.float32))); Ng=f(np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False)[f'T3r3_{s}_gaze']); z=np.load(f'/dev/shm/T1C_{m}_{s}_proxy.npz'); b=None
    for k in [('g1s' if m=='mice1' else 'none')+x for x in('_t0_s0.5','_t1_s0.5','_t1_s0.35','_t1_s0.2','_t0_s0.35')]+['g1s_t1_s0.2']:
        C,w=cf([f(z[k]),H_,Ng]); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
        print(m,f's{s+1} {k:14s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],flush=True)
