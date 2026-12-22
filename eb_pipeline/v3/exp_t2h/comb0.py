import sys; src=open('/home/user/work/exp_hb/comb.py').read().split("A={'pipe")[0]; exec(src)
def S(tag):
    z=np.load(f'/home/user/work/exp_t2h/LL_{m}_3_{tag}_b10.npz',allow_pickle=False); return c0(torch.tensor(z['LL0'][np.argsort(z['truth'])]))
s,u=S('mse8'),S('hb8'); base=None
for k,ms in {'v5':[P,H],'v5 & init b10 mse':[P,s,H],'v5 & init b10 hub':[P,u,H]}.items():
    C,w=cf(ms); h=hits(C); base=h if base is None else base; df=h-base
    print(f'{m} {k:22s} nll {nll(C):.3f} 1-1 {h.mean():.4f} diff {df.mean():+.4f} +- {df.std()/2748**.5:.4f} w',[round(x,3) for x in w.tolist()],flush=True)
