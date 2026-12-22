import sys; sys.argv=[sys.argv[0]]+sys.argv[1:]
src=open('/home/user/work/exp_dec/comb_t2f.py').read().split("for m in ('mice1'")[0]; exec(src)
truth3=np.random.default_rng(3).permutation(2748); inv3=np.argsort(truth3)
c0=lambda L:L-L.max(1,keepdim=True).values
def hits(s):
    L=torch.log_softmax(s.double(),1)
    for _ in range(100): L=L-torch.logsumexp(L,0,keepdim=True); L=L-torch.logsumexp(L,1,keepdim=True)
    return (L.argmax(1)==ar).double()
m=sys.argv[1]
d=np.load(f'/home/user/work/exp_t2c/proxy_{m}_s4_gpu_2v.npz',allow_pickle=False); P=c0(torch.tensor(d['LL'].astype(np.float32)[np.argsort(d['truth'])]))
H=torch.tensor(np.load(D+f'Hp_{m}.npy',allow_pickle=False)).float()[0]
def V(arm,h): return c0(torch.load(f'/home/user/work/exp_hb/dl/models/LL_{arm}_{m}_{h}.pt',weights_only=True).float()[inv3])
mean=lambda *a:c0(sum(a)/len(a))
M={h:V('mse8',h) for h in('w4','b5','b10')}; U={h:V('hb8',h) for h in('w4','b5','b10')}
A={'pipe(v5)':[P,H],'mse b5+b10':[mean(M['b5'],M['b10']),H],'mse all3':[mean(*M.values()),H],'hub b5+b10':[mean(U['b5'],U['b10']),H],
 'mse+hub b5+b10':[mean(M['b5'],M['b10'],U['b5'],U['b10']),H],'pipe & mse b10':[P,M['b10'],H],'pipe & mse b5+b10':[P,mean(M['b5'],M['b10']),H],'pipe & all b10':[P,mean(M['b10'],U['b10']),H]}
base=None
for k,ms in A.items():
    a=cf(ms[:-1])[0] if len(ms)>2 else ms[0]; C,w=cf(ms); h=hits(C); h0=hits(a if len(ms)>2 else a/1.5)
    if base is None: base=h
    df=h-base; print(f'{m} {k:18s} no-dec {h0.mean():.4f} | +dec top1 {top1(C):.4f} nll {nll(C):.3f} 1-1 {h.mean():.4f}  diff {df.mean():+.4f} +- {df.std()/2748**.5:.4f} w',[round(x,2) for x in w.tolist()],flush=True)
