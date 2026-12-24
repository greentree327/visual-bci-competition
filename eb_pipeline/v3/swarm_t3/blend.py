"""scoring: visual views + read-out terms, weights cross-fitted (same recipe as t3u.py). args: mouse session then groups 'label=file[:i,j]' ; '+' joins; first group is the reference"""
import sys; mm,ss=sys.argv[1:3]; GR=sys.argv[3:]; sys.argv=['x']; exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0]); torch.set_num_threads(1)
V=[v for v in torch.tensor(np.load(f'/dev/shm/f_V3_{mm}_{ss}.npy')).float()]; o0=None
import os
if os.environ.get('T1N'): V[0]=c0(torch.tensor(np.load(f'/dev/shm/t1c/{mm}_{int(ss)-1}_proxy.npz')[('g1s' if mm=='mice1' else 'none')+'_t1_s0.2'].astype(np.float32)))
N=2748; I=np.arange(N)
def ld(x): f,_,ix=x.partition(':'); a=torch.tensor(np.load(f)).float(); return [c0(a)] if a.dim()==2 else [c0(a[int(i)]) for i in ix.split(',')]
for g in ['visual=']+GR:
    lab,_,fs=g.partition('='); ms=V+[y for x in fs.split('+') if x for y in ld(x)]; C,w=cf(ms); P=DC.sinkhorn_posterior(C.numpy().astype(np.float32),1.0); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]
    if lab=='visual': ov=o; r=''
    else: o0=o if o0 is None else o0; r=f'vs visual {(o-ov).mean():+.2f} +- {(o-ov).std()/N**.5:.2f}, vs first {(o-o0).mean():+.2f} +- {(o-o0).std()/N**.5:.2f}'
    print(f'{mm} s{ss} {lab:22s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} {r} expected {(P*U.T[:N]).sum(1).mean() if 0 else (P@np.asarray(U).T)[I,a].mean():.2f} w',[round(x,2) for x in w.tolist()],flush=True)
