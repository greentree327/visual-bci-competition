import sys,glob; src=open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]; exec(src); torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment
ld=lambda f:torch.tensor(np.load(f,allow_pickle=False).astype(np.float32)); I=np.arange(2748); FPD={q:np.load(f'/home/user/work/exp_prev/fp_{q}.npz') for q in('mice1','mice2')}
def st(C): C=C.double(); nll=-(C.diag()-C.logsumexp(1)); a=linear_sum_assignment(-C.numpy())[1]; return nll.numpy(),(a==I).astype(float)
def cmp(n,base,mm,key):
    n0,a0=st(cf(base)[0])
    for k in(3,6,12): n1,a1=st(cf(base+[torch.tensor(FPD[mm][f'{key}_{k}'].astype(np.float32))])[0]); d=n1-n0; q=a1-a0; print(n,'k',k,'NLL %.3f -> %.3f (%+.4f +- %.4f) | one-to-one %.4f -> %.4f (%+.4f +- %.4f)'%(n0.mean(),n1.mean(),d.mean(),d.std()/52.4,a0.mean(),a1.mean(),q.mean(),q.std()/52.4),flush=True)
for mm in('mice1','mice2'):
    for s in(0,3): cmp(f'T3 {mm} s{s+1}',[c0(ld(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{mm}_{s}_i-*_v6.npy')[0])),ld(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{mm}.npy')[{0:0,3:1}[s]]],mm,f'T3_{s}')
    m=mm; sys.argv=['x',m]; exec(open('/home/user/work/exp_syn/comb.py').read().split("v7=None")[0]); cmp(f'T2 {mm}',[P,B,H],mm,'T2')
