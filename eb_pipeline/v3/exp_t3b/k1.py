# kernel upgrade test for the KRR encoder (cheap, T3-relevant because templates ~ encoder prior). FEV on held-out chars (fold 0,1), b5.
import os; os.environ['NT']='1'
import sys; sys.path.insert(0,'/home/user/work/exp_enc'); from common import *
import time
t=time.time(); F0=torch.load('/home/user/work/exp_t3/cv_cache.pt',weights_only=False)['F']; print('feat',F0.shape,time.time()-t,flush=True)
def kr_fit(Ktr,Kte,Y,lam):
    ev,V=torch.linalg.eigh(Ktr); return ev,V
class KR:
    def __init__(s,Ktr,Kte): s.Ktr=Ktr; s.Kte=Kte; s.ev,s.V=torch.linalg.eigh(Ktr)
    def __call__(s,Y,lam):
        my=Y.mean(0); al=s.V@((s.V.T@torch.tensor(Y-my,dtype=torch.float64))/(s.ev+lam)[:,None]); return (s.Ktr@al).numpy()+my,(s.Kte@al).numpy()+my
def kern(F,kind,par):
    A=torch.tensor((F-F.mean(0))/(F.std(0)+1e-6),dtype=torch.float64); G=A@A.T
    if kind=='lin': return G
    d=torch.diag(G); D2=(d[:,None]+d[None]-2*G).clamp_min(0); med=D2.median()
    if kind=='rbf': return torch.exp(-D2/(par*med))*d.mean()
    if kind=='mix': return 0.5*G+0.5*torch.exp(-D2/(par*med))*d.mean()
Zs={m:load_train(m,'b5')[0] for m in MICE}
def evalK(K,nm,lams):
    for lam in lams:
        res=[]
        for m in MICE:
            Z=Zs[m]; fv=[]
            for f in (0,1):
                tr=FOLDS!=f; te=np.flatnonzero(~tr); trn=np.flatnonzero(tr)
                kr=KRS[(nm,f)] if (nm,f) in KRS else KRS.setdefault((nm,f),KR(K[np.ix_(trn,trn)],K[np.ix_(te,trn)]))
                o=RP.enc_two_stage(kr,Z[:,tr].mean((0,2)),[Z[s,tr].mean(1) for s in range(4)],lam=lam)
                fv.append(np.mean([fev(o[s][1],Z[s],te) for s in range(4)]))
            res.append(np.mean(fv))
        print(f'{nm:10s} lam {lam} FEV mice1 {res[0]:.4f} mice2 {res[1]:.4f}',flush=True)
KRS={}
sc=float(torch.diag(kern(F0,'lin',0)).mean())
for par in (1,4):
    K=kern(F0,'rbf',par)
    evalK(K,f'rbf{par}',[(l1,10*l1) for l1 in (100,400,1600,6000)])
