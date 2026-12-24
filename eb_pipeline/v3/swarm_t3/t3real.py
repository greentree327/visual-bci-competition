"""REAL Task 3. args: mouse session(1-4) iters. Order = 7 other recordings + session 5 (own session excluded: /dev/shm/f_JR_*). -> t3real_{m}_{s}.npz E (rows = test trials in file order, columns = characters), Eb = agent b's read-out"""
import sys; mm,ss,IT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); import time; t0=time.time()
from prepreal import pieces4,np,torch,N; DD=pieces4(mm,ss); import gc,resource; gc.collect(); from bpr import *; from bsolve import bsolve; torch.set_num_threads(1)
peak=lambda:'peak GB %.2f %.0fs'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,time.time()-t0); print(mm,ss,'pieces',peak(),flush=True)
P0=np.load(f'/home/user/work/exp_ord2/PT3_{mm}_{ss-1}.npy').astype(np.float32); C0=torch.log(torch.tensor(P0)+1e-9); C0=C0-C0.max(1,keepdim=True)[0]; J=torch.tensor(np.load(f'/dev/shm/f_JR_{mm}_{ss}.npy')); J[:,I_,I_]=-30
Eb=bsolve(DD,J); torch.set_num_threads(1); del DD['E1'],DD['E2']; bp=BP(DD,J,C0)
for it in range(1,IT+1): S=bp.step(); print('   BP it',it,'order sum p2/N %.3f, posterior max mean %.3f, unknown-trial evidence at v9 confident answers %.2f'%(np.mean([bp.stat[r][0] for r in range(5)])/N,bp.post.float().max(1)[0].mean(),(S-S.mean(1,keepdim=True)).gather(1,torch.tensor(P0.argmax(1))[:,None])[torch.tensor(P0.max(1)>.5)].mean()),peak(),flush=True)
assert torch.isfinite(S).all() and torch.isfinite(Eb).all(); np.savez(f'/dev/shm/f_t3real_{mm}_{ss}.npz',E=S.half().numpy(),Eb=Eb.half().numpy())
