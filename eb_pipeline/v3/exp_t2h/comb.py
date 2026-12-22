import sys
src=open('/home/user/work/exp_hb/comb.py').read().split("A={'pipe")[0]; exec(src)
def S(tag):
    z=np.load(f'/home/user/work/exp_t2h/LL_{m}_3_{tag}_b10.npz',allow_pickle=False); return c0(torch.tensor(z['LL'][np.argsort(z['truth'])]))
s,u=S('mse8'),S('hb8'); base=None
A={'v5':[P,H],'v5 & raw b10':[P,M['b10'],H],'v5 & ST b10 mse':[P,s,H],'v5 & ST b10 hub':[P,u,H],'v5 & ST b10 both':[P,mean(s,u),H],'mean3 (2v,2v,b10mse)':[mean(P,P,s),H],'mean3 hub':[mean(P,P,u),H],'ST b10 mse only':[s,H]}
for k,ms in A.items():
    C,w=cf(ms); h=hits(C); base=h if base is None else base; df=h-base
    print(f'{m} {k:22s} nll {nll(C):.3f} 1-1 {h.mean():.4f} diff {df.mean():+.4f} +- {df.std()/2748**.5:.4f} w',[round(x,2) for x in w.tolist()],flush=True)
