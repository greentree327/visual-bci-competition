"""Held-out Task 2 (session 4 of MOUSE) with idread. usage: t2id.py MOUSE links.npy R.f4 [passes]"""
import os,sys,time; H='/home/user/work/swarm/b/'; sys.path.insert(0,H); a_=sys.argv; import numpy as np,torch,idread; torch.set_num_threads(1); m,lf,rf=a_[1:4]; NP=int(a_[4]) if len(a_)>4 else 3; t0=time.time(); os.chdir('/home/user/work/exp_link'); sys.path.insert(0,'.'); sys.argv=['c2n.py',m]; exec(open('/home/user/work/exp_gaze/c2n.py').read().split("\nA={")[0]); V=[g,H_ if 0 else globals()['H'],N2]; N=2748; torch.set_num_threads(1); b=None; SV=[]; T_=lambda x:torch.tensor(x.astype(np.float32)); c0_=lambda t:t-t.max(1,keepdim=True)[0]
def rep(lab,ms):
    global b
    C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b; lp=(C-torch.logsumexp(C,1,keepdim=True)).diag().numpy(); SV.append((-lp,o)); print('%.4f'%-lp.mean(),m,f'{lab:44s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],f'{time.time()-t0:.0f}s',flush=True); return C
def sink(C): P=np.asarray(DC.sinkhorn_posterior(C.numpy().astype(np.float32),T=1.0)); return P/P.sum(1,keepdims=True)
C0=rep('v9 blend',V); from real import clock; from cal import ck as CK_; ck=CK_(m+'_4','',os.environ.get('TCK','mix')); D=np.asarray(np.load(lf,mmap_mode='r')[:4*N,:4*N]); R=np.fromfile(rf,np.float32).reshape(5,N,N); C=C0
for r in R: np.fill_diagonal(r,0)
print('order sum p2 %.0f'%(R**2).sum(),flush=True)
for it in range(NP):
    E,Q=idread.evidence(D,R,sink(C),ck,refine=1); C=rep(f'order, pass {it+1} (test rounds certainty {Q.max(1).mean():.2f})',V+[c0_(T_(E))])
p=np.random.default_rng(1).permutation(N); E,Q=idread.evidence(D,R[:,p][:,:,p],sink(C0),ck,refine=0); rep('control: characters of the order permuted',V+[c0_(T_(E))])

np.savez(os.environ['SAVE'],nll=np.stack([x[0] for x in SV]),ocf=np.stack([np.asarray(x[1]) for x in SV]))   # rows: blend, pass 1.., permuted
