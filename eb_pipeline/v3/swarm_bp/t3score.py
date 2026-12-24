import os,sys; os.chdir('/home/user/work/exp_link'); sys.path.insert(0,'.')
"""Task-3 proxy: base pipeline (old / Task-1 noise) x contrastive network files x order terms. usage: blt2.py [NEWNET_DIR]"""
import sys; MM=sys.argv[1]; ND=None; sys.argv=['x']; exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0])
for m,s in((MM,3),):
    f=lambda a:c0(torch.tensor(np.asarray(a).astype(np.float32))); H_=f(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[1]); g=lambda d:f(np.load(f'{d}/N_r3_{m}.npz',allow_pickle=False)[f'T3r3_{s}_gaze']); N0=g('/home/user/work/exp_nc/dl'); k='g1s' if m=='mice1' else 'none'
    P0=f(np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz')[k]); P1=f(np.load(f'/dev/shm/t1c/{m}_{s}_proxy.npz')[k+'_t1_s0.2']); o_=np.load(f'/dev/shm/t1c/ord_{m}_{s}.npz'); O=[f(o_['cl_0']),f(o_['cl_1'])]; e_=np.load(f'/dev/shm/b_t3_{m}.npz'); A={'v9':[P0,H_,N0],'v9+T1 noise':[P1,H_,N0],'v9+order':[P0,H_,N0]+O,'v9+T1 noise+order':[P1,H_,N0]+O,'BP order':[P1,H_,N0,f(e_['E'])],'permuted BP (control)':[P1,H_,N0,f(e_['S'])]}
    if ND: N1=g(ND); A.update({'net alone old':[N0],'net alone new':[N1],'new net':[P1,H_,N1],'both nets':[P1,H_,N0,N1],'new net+order':[P1,H_,N1]+O,'both nets+order':[P1,H_,N0,N1]+O})
    b=None
    for lab,V in A.items():
        C,w=cf(V); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; r='v9+order' if 'order' in lab else 'v9'; b=b or {}; b.setdefault(lab,o); z=b[r]
        print(m,f's{s+1} {lab:20s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-z).mean():+.2f} +- {(o-z).std()/2748**.5:.2f} vs {r}) w',[round(x,2) for x in w.tolist()],flush=True)
