"""Real held-out proxy. args: mouse session iters control(0|1=permuted order) [temperature of J]"""
import sys,os; mm,ss,IT,CT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); TJ=float(sys.argv[5]) if len(sys.argv)>5 else 1.; import time; t0=time.time()
from prepreal import pieces,np,torch,N; DD=pieces(mm,ss); import gc,resource; gc.collect(); print('pieces ready peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),f'{time.time()-t0:.0f}s',flush=True)
sys.argv=['x']; exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0]); DCU,GI=U,G; from bpr import *; torch.set_num_threads(1); V=torch.tensor(np.load(f'/dev/shm/f_V3_{mm}_{ss}.npy')).float()
def score(lab,ms,base=None):
    C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),GI,mode='mbr_hung',T=1.0,U=DCU)['assign']; o=DCU[a,np.arange(N)]; b=o if base is None else base
    print(f'{mm} s{ss} ctl{CT} TJ{TJ} {lab:18s} nll {nll(C):.4f} top1 {(a==np.arange(N)).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/N**.5:.2f}) w',[round(x,2) for x in w.tolist()],f'{time.time()-t0:.0f}s',flush=True); return C,o
Vl=[v for v in V]; C0,b0=score('visual',Vl); C0=C0-C0.max(1,keepdim=True)[0]; J=torch.tensor(np.load(f'/dev/shm/f_J_{mm}_{ss}.npy'))
if CT: q=torch.tensor(np.random.default_rng(5).permutation(N)); J=J[:,q][:,:,q]
if TJ!=1: J=(J.float()*TJ).half()
J[:,I_,I_]=-30
A,B,AB=ours(DD,J); _,o1=score('ours A,B',Vl+[c0(A),c0(B)],b0); score('ours joint rounds',Vl+[c0(AB)],o1); del DD["E1"],DD["E2"]
np.save(f'/dev/shm/f_ours_{mm}_{ss}_{CT}.npy',torch.stack([A,B,AB]).half().numpy()); del A,B,AB; gc.collect()
bp=BP(DD,J,C0)
for it in range(1,IT+1):
    S=bp.step(); st=bp.stat; print('   BP it',it,'order here: sum p2/N %.3f; posterior at truth %.3f, max %.3f'%(np.mean([st[r][0] for r in range(5)])/N,bp.post[I_,I_].float().mean(),bp.post.float().max(1)[0].mean()),'peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True); score(f'BP it {it} vs ours',Vl+[c0(S)],o1); np.save(f'/dev/shm/f_bp_{mm}_{ss}_{CT}.npy',S.half().numpy())
