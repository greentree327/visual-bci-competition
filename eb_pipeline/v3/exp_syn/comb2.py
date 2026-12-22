import sys; src=open('/home/user/work/exp_syn/comb.py').read().split("A={'v7'")[0]; exec(src)
r=S['real']; X=lambda f:c0(torch.tensor(np.load('/home/user/work/exp_lm/'+f).astype(np.float32))); L=c0((X(f'L_{m}_both_0_900.npy')+X(f'E_{m}_b5_both_1_1500.npy'))/4+X(f'E_{m}_w4_both_0_1500.npy')/2)
print(m,'decoder alone 1-1: old',round(hits(H).mean().item(),4),'new',round(hits(r).mean().item(),4),'mean of both',round(hits(H+r).mean().item(),4),flush=True)
for k,ms in {'v7':[P,B,H],'v7 + dec real':[P,B,H,r],'v7 + dec real + learned':[P,B,L,H,r]}.items():
    C,w=cf(ms); h=hits(C); v7=h if v7 is None else v7; print(m,f'{k:24s} nll {nll(C):.3f} 1-1 {h.mean():.4f} vs v7 {(h-v7).mean():+.4f} +- {(h-v7).std()/2748**.5:.4f} w',[round(q,2) for q in w.tolist()],flush=True)
