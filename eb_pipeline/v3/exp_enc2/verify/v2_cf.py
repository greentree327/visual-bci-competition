import os; os.environ['NT']='1'
import sys; sys.path.insert(0,'/home/user/work/exp_enc'); sys.path.insert(0,'/home/user/work/exp_enc2')
from common import *
torch.set_num_threads(1)
import cnn2
from scipy.optimize import linear_sum_assignment as lsa
E='/home/user/work/exp_enc2/'; X=torch.tensor(IMG)[:,None]
def myfev(P,Zs):
    # independent: split trials 0,1 vs 2,3 ; signal var = cov between half means ; explained = 2cov(P,y)-var(P) form -> 1 - (mse - noise)/signal
    y=Zs.mean(1); a=Zs[:,:2].mean(1); b=Zs[:,2:].mean(1)
    sig=((a-a.mean(0))*(b-b.mean(0))).mean(0)            # unbiased signal variance per feature
    mse_cross=((P-a)*(P-b)).mean(0)                      # unbiased E (P-signal)^2
    return float(1-mse_cross.sum()/sig.sum())
Zc={m:load_train(m,'b5')[0] for m in MICE}
for tag in ['p1_f0_s0','p1_f3_s1','p1_f-1_s0']:
    d=torch.load(E+f'models/{tag}.pt',weights_only=False); net=cnn2.Enc(d['cfg']); net.load_state_dict(d['state'])
    p=cnn2.predict(net,X); f=d['fold']
    if f>=0:
        r=np.load(E+f'raw/{tag}.npz'); print(tag,'raw te reproduced from checkpoint maxdiff',max(np.abs(p[m,'b5'][:,FOLDS==f]-r[f'te_{m}_b5']).max() for m in MICE))
    for m in MICE:
        print(tag,m,'FEV(b5) by char fold [mean over sessions]:',' '.join('%.3f'%np.mean([myfev(p[m,'b5'][s][FOLDS==k],Zc[m][s][FOLDS==k]) for s in range(4)]) for k in range(5)),'  held-out fold =',f,flush=True)
# independent recompute of the headline table from the pred file
rng=np.random.default_rng(12345)
for m in MICE:
    P=np.load(E+f'pred_{m}.npz'); P0=np.load(f'/home/user/work/exp_enc/pred_{m}.npz'); Z=Zc[m]
    for name,T in [('enc1 cnn',P0['b5_cnn_cf']),('enc1 stack',P0['b5_stack_cf']),('cnn2',P['b5_cnn2_cf']),('stack2',P['b5_stack2_cf'])]:
        fv=np.mean([myfev(T[s],Z[s]) for s in range(4)]); fo=np.mean([[fev(T[s][FOLDS==k],Z[s],np.flatnonzero(FOLDS==k)) for s in range(4)] for k in range(5)])
        acc=[];accw=[];t1=[]
        for k in range(5):
            te=rng.choice(np.flatnonzero(FOLDS==k),340,replace=False); tr=np.flatnonzero(FOLDS!=k); pc=rng.permutation(340)
            tot=0
            for s in range(4):
                C=noise_cov(Z[s][tr]); Sg=(0.5*C+0.5*np.diag(np.diag(C)))/4+0.1*np.diag(np.diag(C)); Si=torch.linalg.inv(torch.tensor(Sg)).numpy()
                x=Z[s][te].mean(1).astype(np.float64); Tc=T[s][te][pc].astype(np.float64)   # candidates in shuffled order
                LL=x@Si@Tc.T-0.5*np.einsum('cd,de,ce->c',Tc,Si,Tc)[None]
                a=lsa(-LL)[1]; acc.append((pc[a]==np.arange(340)).mean()); accw.append((pc[np.roll(a,1)]==np.arange(340)).mean()); tot=tot+LL
            t1.append((pc[tot.argmax(1)]==np.arange(340)).mean())
        print(f'{m} {name}: FEV mine {fv:.3f} (their estimator {fo:.3f}) | id4 fresh-340 shuffled {np.mean(acc):.3f} | wrong-truth control {np.mean(accw):.3f} | pooled16 top1 {np.mean(t1):.3f}',flush=True)
