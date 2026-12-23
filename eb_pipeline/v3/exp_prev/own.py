# is the repeatable 0-20 / 20-40 ms activity explained by the character's OWN picture (held-out characters)? plus: diagonal and index-offset tests of the link evidence
from em import *
import sys
torch.set_num_threads(2); h=np.random.default_rng(1).permutation(N); FO5=np.array_split(h,5)
for m in MICE:
    Y,H=prep(m); U=MICE[m]; F=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz',allow_pickle=False)['b5_cnn2_cf'].mean(0).reshape(N,-1); F=(F-F.mean(0)); F/=F.std()
    for k,lab in((0,'0-20 ms'),(1,'20-40 ms')):
        y=Y[...,k*U:(k+1)*U].astype(np.float64); R=y-y.mean(2,keepdims=True); S=np.mean([np.cov(R[s].reshape(-1,U).T) for s in range(4)],0); L=np.linalg.cholesky(np.linalg.inv(sh(S,.1))); g=(y@L); a=g.mean(2); a-=a.mean(1,keepdims=True)
        cross=np.mean([(a[s]*a[q]).sum(1).mean() for s in range(4) for q in range(s)]); same=np.mean([((g[s][:,i]-g[s][:,i].mean(0))*(g[s][:,j]-g[s][:,j].mean(0))).sum(1).mean() for s in range(4) for i in range(4) for j in range(i)])
        yb=a.mean(0); best=-9
        for lam in(3e2,3e3,3e4,3e5):
            P=np.zeros_like(yb)
            for te in FO5: tr=np.setdiff1d(h,te); P[te]=F[te]@np.linalg.solve(F[tr].T@F[tr]+lam*np.eye(F.shape[1]),F[tr].T@yb[tr])
            v=2*(P*yb).sum(1).mean()-(P**2).sum(1).mean(); best=max(best,v)
        # split-session version: predict sessions 1,2 mean from own picture, corr with sessions 3,4
        print(m,lab,'repeatable signal power: between days %.4f, within day %.4f | explained by own picture (held-out characters) %.4f = %.0f%%'%(cross,same,best,100*best/cross),flush=True)
A,B=[sum(e.float() for e in torch.load(f'p1_{m}_0.7.pt')) for m in MICE]
for n,E in(('mice1',A),('mice2',B),('both',A+B)):
    d=E.diag().clone(); X=dc(E); r=(E>d[:,None]).sum(1).float(); idx=(torch.arange(N)[:,None]-torch.arange(N))%N; o=torch.zeros(N).scatter_add_(0,idx.flatten(),X.flatten())/N; o=(o-o.mean())/o.std(); t=o.abs().topk(4); print(n,'own character as predecessor: median rank %.0f of %d | index offsets with largest |z|:'%(r.median(),N),[(int(i),round(float(o[i]),1)) for i in t.indices])
