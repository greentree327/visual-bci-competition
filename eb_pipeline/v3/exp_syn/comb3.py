import sys,glob; src=open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]; exec(src); torch.set_num_threads(2)
m=sys.argv[1]; s=int(sys.argv[2]); k={0:0,3:1}[s]; ld=lambda f:torch.tensor(np.load(f,allow_pickle=False).astype(np.float32))
P=c0(ld(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{m}_{s}_i-*_v6.npy')[0])); C_=ld(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy')[k]; r=torch.tensor(np.load(f'dl3/T3_p3_{m}_{s+1}.npz',allow_pickle=False)['L'].astype(np.float32)); b=None
for n,ms in {'v7 (pipe+old dec)':[P,C_],'pipe+new dec':[P,r],'pipe+both':[P,C_,r]}.items():
    C,w=cf(ms); h=hits(C); b=h if b is None else b; print(m,'s',s+1,f'{n:18s} nll {nll(C):.3f} top1 {top1(C):.4f} 1-1 {h.mean():.4f} vs v7 {(h-b).mean():+.4f} +- {(h-b).std()/2748**.5:.4f} w',[round(q,2) for q in w.tolist()],flush=True)
