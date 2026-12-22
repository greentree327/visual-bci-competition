import sys; src=open('/home/user/work/exp_hb/comb.py').read().split("def V(arm")[0]; exec(src)
z=np.load(f'/home/user/work/exp_t2h/LL_{m}_3_hb8_b10.npz',allow_pickle=False); B=c0(torch.tensor(z['LL0'][np.argsort(z['truth'])])); L=torch.tensor(np.load(f'L_{m}_both_0_900.npy').astype(np.float32)); v5=hits(cf([P,H])[0]); v7=None
for k,ms in {'v7 (v5+b10)':[P,B,H],'v7+learned':[P,B,L,H]}.items():
    C,w=cf(ms); h=hits(C); v7=h if v7 is None else v7; print(m,k,f'nll {nll(C):.3f} 1-1 {h.mean():.4f} vs v5 {(h-v5).mean():+.4f} vs v7 {(h-v7).mean():+.4f} +- {(h-v7).std()/2748**.5:.4f} w',[round(q,2) for q in w.tolist()],flush=True)
