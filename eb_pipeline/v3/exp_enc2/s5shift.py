# Label-free glyph-shift estimate for an unlabeled block of the 2748 seen chars (session 5 = Task 2), by the marginal likelihood
#   score(shift) = mean_i logsumexp_c log N(x_i ; a + b*T_c(shift), v/n + h)   (diag; b,h calibrated on train sessions, held-out chars)
# validated on train sessions 1-4 treated as unlabeled (rows = 4-trial char means, identity not used) against the labeled estimate.
# usage: s5shift.py GRID.npz FOLD [readout=4]
import sys; sys.path.insert(0,'/home/user/work/exp_enc')
from common import *
from shiftscan_util import subpix
g=np.load(sys.argv[1]); fold=int(sys.argv[2]); ro=int(sys.argv[3]) if len(sys.argv)>3 else 4; R=int(g['R']); te=np.flatnonzero(FOLDS==fold)
def zs(F):  # F [N,R,D] raw features -> z-scored on the block's own trials
    return (F-F.mean((0,1)))/(F.std((0,1))+1e-6)
FULL=int(os.environ.get('FULL','0')); ONLY=os.environ.get('ONLY','')
def scores(T,x,v,n,b,h,labels=None,C=None):
    """T [K,K,N,D] templates (centred), x [M,D] row means, v [D] trial noise var. -> marginal-likelihood map, labeled-loglik map (if labels)"""
    K=T.shape[0]; ML=np.zeros((K,K)); LB=np.zeros((K,K)); AC=np.zeros((K,K)); s2=torch.tensor(v/n+h); xt=torch.tensor(x)
    for i in range(K):
        for j in range(K):
            t=torch.tensor(T[i,j].astype(np.float32))*torch.tensor(b)
            if C is not None:
                if i==0 and j==0:
                    Sg=torch.tensor((0.5*C+0.5*np.diag(np.diag(C)))/n+np.diag(h)); ev,V=torch.linalg.eigh(Sg); L=((V/ev.sqrt())@V.T).float(); xw=xt@L
                tw=t@L; LL=xw@tw.T-0.5*(tw**2).sum(1)[None]-0.5*(xw**2).sum(1)[:,None]
            else: LL=(xt/s2)@t.T-0.5*((t**2)/s2).sum(1)[None]-0.5*((xt**2)/s2).sum(1)[:,None]
            ML[i,j]=torch.logsumexp(LL,1).mean().item()
            if labels is not None: LB[i,j]=LL[torch.arange(len(x)),torch.tensor(labels)].mean().item(); AC[i,j]=(LL.argmax(1).numpy()==labels).mean()
    return ML,LB,AC
for m in MICE:
    if ONLY and m!=ONLY: continue
    T=g[f'{m}_b5'][:,:,ro].astype(np.float32); T=T-T.mean(2,keepdims=True)      # K,K,2748,D
    Z,mu,sd=load_train(m,'b5')
    # calibrate slope b and model-error variance h per feature on train sessions, held-out chars, at each session's best labeled shift
    bs=[];hs=[]; best=[]
    for s in range(4):
        y=Z[s][te].mean(1); y=y-y.mean(0); nv=Z[s][te].var(1,ddof=1).mean(0)/4
        M=np.array([[-((T[i,j][te]-T[i,j][te].mean(0)-y)**2).mean() for j in range(2*R+1)] for i in range(2*R+1)]); bi,sp=subpix(M); best.append(sp)
        p=T[bi[0]+R,bi[1]+R][te]; p=p-p.mean(0); b=(p*y).sum(0)/(p*p).sum(0); bs.append(b); hs.append(np.maximum(((y-b*p)**2).mean(0)-nv,0.01))
    b=np.mean(bs,0).astype(np.float32); h=np.mean(hs,0).astype(np.float32)
    print(f'\n=== {m}: calib slope mean {b.mean():.2f}, model-error var mean {h.mean():.3f}; labeled best shifts (held-out chars) '+' '.join(f'({a:+.1f},{c:+.1f})' for a,c in best))
    for s in range(4):
        d=np.load(O+f'train_{m}_{s+1}.npz'); o=np.argsort(d['y'],kind='stable'); F=zs(feat(d['X'][o],'b5').reshape(2748,4,-1))
        perm=np.random.default_rng(s).permutation(2748); x=F.mean(1)[perm]; v=F.var(1,ddof=1).mean(0)
        Cn=noise_cov(F) if FULL else None
        ML,LB,AC=scores(T,x,v,4,b,h,labels=perm,C=Cn)
        print(f'train s{s+1} treated as unlabeled: marginal-lik best {subpix(ML)[0]} sub ({subpix(ML)[1][0]:+.2f},{subpix(ML)[1][1]:+.2f}) | labeled-lik best {subpix(LB)[0]} | top1 at ML-best {AC.flat[ML.argmax()]:.3f} at (0,0) {AC[R,R]:.3f}; ML gain over (0,0) {ML.max()-ML[R,R]:.3f} nats/row',flush=True)
    d=np.load(O+f't2_{m}_5.npz'); F=zs(feat(d['X'],'b5')); x=F.mean(1); v=F.var(1,ddof=1).mean(0)
    Cn=noise_cov(F) if FULL else None
    ML,_,_=scores(T,x,v,4,b,h,C=Cn); bi,sp=subpix(ML)
    print(f'SESSION 5 (T2): marginal-lik best {bi} sub ({sp[0]:+.2f},{sp[1]:+.2f}); ML gain over (0,0) {ML.max()-ML[R,R]:.3f} nats/row'); print(np.round(ML-ML.max(),2))
    np.save(f'raw/s5ML_{m}_ro{ro}_full{FULL}.npy',ML)
    # split-half stability: two halves of the rows
    for hf in range(2):
        ML2,_,_=scores(T,x[hf::2],v,4,b,h,C=Cn); print('  half',hf,subpix(ML2)[0],'sub',np.round(subpix(ML2)[1],2))
