import sys; src=open('/home/user/work/exp_hb/comb.py').read().split("def V(arm")[0]; exec(src)
z=np.load(f'/home/user/work/exp_t2h/LL_{m}_3_hb8_b10.npz',allow_pickle=False); B=c0(torch.tensor(z['LL0'][np.argsort(z['truth'])])); v7=None; R=lambda a:c0(torch.tensor(np.load(f'/home/user/work/exp_syn/dl/H_{a}_{m}.npy',allow_pickle=False).astype(np.float32)))
S={a:R(a) for a in('real','syn50','syn80','syn50k')}; A={'v7':[P,B,H]}
for a in S: A['v7, dec->'+a]=[P,B,S[a]]
for a in ('syn50','syn80','syn50k'): A['v7 + '+a]=[P,B,H,S[a]]
for k,ms in A.items():
    C,w=cf(ms); h=hits(C); v7=h if v7 is None else v7; print(m,f'{k:18s} nll {nll(C):.3f} 1-1 {h.mean():.4f} vs v7 {(h-v7).mean():+.4f} +- {(h-v7).std()/2748**.5:.4f} w',[round(q,2) for q in w.tolist()],flush=True)
