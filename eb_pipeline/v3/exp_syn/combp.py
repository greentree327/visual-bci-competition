import sys; src=open('/home/user/work/exp_syn/comb.py').read().split("S={a:R(a)")[0]; exec(src)
Q=lambda a:c0(torch.tensor(np.load(f'/home/user/work/exp_syn/dlp/H_{a}_{m}.npy',allow_pickle=False).astype(np.float32))); r,p5,p1=R('real'),Q('pair05'),Q('pair10')
o=hits(r)
for k,h in {'real':o,'pair05':hits(p5),'pair10':hits(p1)}.items(): print(m,'alone 1-1',k,f'{h.mean():.4f} vs real {(h-o).mean():+.4f} +- {(h-o).std()/2748**.5:.4f}',flush=True)
b=None
for k,ms in {'v7':[P,B,H],'v8 rule: + real':[P,B,H,r],'v7 + pair05':[P,B,H,p5],'v7 + pair10':[P,B,H,p1],'v7 + (real+pair05)/2':[P,B,H,(r+p5)/2]}.items():
    C,w=cf(ms); h=hits(C); b=h if b is None else b; print(m,f'{k:22s} nll {nll(C):.3f} 1-1 {h.mean():.4f} vs v7 {(h-b).mean():+.4f} +- {(h-b).std()/2748**.5:.4f} w',[round(q,2) for q in w.tolist()],flush=True)
