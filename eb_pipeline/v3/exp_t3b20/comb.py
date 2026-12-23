import sys,glob; src=open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]; exec(src); torch.set_num_threads(2)
m=sys.argv[1]; s=int(sys.argv[2]); k={0:0,3:1}[s]; ld=lambda f:torch.tensor(np.load(f,allow_pickle=False).astype(np.float32)); b=None
P=c0(ld(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{m}_{s}_i-*_v6.npy')[0])); H=ld(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy')[k]; B=c0(ld(f'/home/user/work/exp_t3b20/LL_{m}_{s}.npy'))
for n,ms in {'6 views':[P],'21 ms alone':[B],'6 views + 21 ms':[P,B],'v8 (6 views + dec)':[P,H],'v8 + 21 ms':[P,B,H]}.items():
    C,w=cf(ms); h=hits(C); b=h if n in('6 views','v8 (6 views + dec)') else b; print(m,'s',s+1,f'{n:20s} nll {nll(C):.3f} top1 {top1(C):.4f} 1-1 {h.mean():.4f} vs ref {(h-b).mean():+.4f} +- {(h-b).std()/2748**.5:.4f} w',[round(q,2) for q in w.tolist()],flush=True)
