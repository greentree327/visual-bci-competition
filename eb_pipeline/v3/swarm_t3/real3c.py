"""Real held-out proxy. args: mouse session iters control(0|1=permuted order) [temperature of J]"""
import sys,os; mm,ss,IT,CT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); TJ=float(sys.argv[5]) if len(sys.argv)>5 else 1.; import time; t0=time.time()
from prepclean import pieces,np,torch,N; DD=pieces(mm,ss); PI=torch.tensor(DD.pop('PI')); CP=float(os.environ.get('CP','1')); DD['clk']=DD['clk']**CP; DD['clk']/=DD['clk'].sum(1,keepdim=True); BK=torch.argsort(PI); import gc,resource; gc.collect(); print('pieces ready peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),f'{time.time()-t0:.0f}s',flush=True)
from bpr import *; V=np.load(f'/dev/shm/f_V3_{mm}_{ss}.npy'); W3={('mice1',4):(.293,.233,.498),('mice2',4):(.401,.243,.341),('mice1',1):(.4,.256,.3),('mice2',1):(.382,.183,.412)}[mm,ss]; C0=sum(w*torch.tensor(v).float() for w,v in zip(W3,V)); C0=C0-C0.max(1,keepdim=True)[0]; C0=C0[PI]; del V   # W3: visual weights of the v9 blend on these rows (three numbers)
TG=os.environ.get('TAG',''); J=torch.tensor(np.load(f'/dev/shm/{os.environ.get('JT','f_J')}_{mm}_{ss}.npy'))
if CT: q=torch.tensor(np.random.default_rng(5).permutation(N)); J=J[:,q][:,:,q]
if TJ!=1: J=(J.float()*TJ).half()
J[:,I_,I_]=-30
if TG:
    from bsolve import bsolve; torch.set_num_threads(1); E=bsolve(DD,J); assert torch.isfinite(E).all(); np.save(f'/dev/shm/f_b_{mm}_{ss}_{CT}{TG}.npy',E[BK].half().numpy()); del E
del DD['E1'],DD['E2']; gc.collect(); print('ours done',f'{time.time()-t0:.0f}s',flush=True)
bp=BP(DD,J,C0,use_T=os.environ.get('UT','1')=='1')
for it in range(1,IT+1):
    S=bp.step(); st=bp.stat; print('   BP it',it,'order here: sum p2/N %.3f; posterior at truth %.3f, max %.3f'%(np.mean([st[r][0] for r in range(5)])/N,bp.post[I_,PI].float().mean(),bp.post.float().max(1)[0].mean()),'peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),f'{time.time()-t0:.0f}s',flush=True); np.save(f'/dev/shm/f_bp_{mm}_{ss}_{CT}{TG}_{it}.npy',S[BK].half().numpy())
