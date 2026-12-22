import sys; src=open('/home/user/work/exp_hb/comb.py').read().split("def V(arm")[0]; exec(src)
z=np.load(f'/home/user/work/exp_t2h/LL_{m}_3_hb8_b10.npz',allow_pickle=False); B=c0(torch.tensor(z['LL0'][np.argsort(z['truth'])])); R=lambda f:c0(torch.tensor(np.load(f).astype(np.float32)))
a,b,w4=R(f'L_{m}_both_0_900.npy'),R(f'E_{m}_b5_both_1_1500.npy'),R(f'E_{m}_w4_both_0_1500.npy'); ens=c0((a+b)/4+w4/2); v7=None
for k,ms in {'v7':[P,B,H],'+b5 s1':[P,B,b,H],'+w4':[P,B,w4,H],'+b5(2)':[P,B,c0((a+b)/2),H],'+b5(2)&w4 mean':[P,B,ens,H]}.items():
    C,w=cf(ms); h=hits(C); v7=h if v7 is None else v7; print(m,f'{k:16s} nll {nll(C):.3f} 1-1 {h.mean():.4f} vs v7 {(h-v7).mean():+.4f} +- {(h-v7).std()/2748**.5:.4f} w',[round(q,2) for q in w.tolist()],flush=True)
