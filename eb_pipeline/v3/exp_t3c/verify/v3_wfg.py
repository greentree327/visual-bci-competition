# verifier: independent WITHIN-FOLD proxy (hold out repeat REP of session s only; candidates of each fold unseen by the cf encoders).
# usage: v3_wfg.py mouse s rep [views]   variants: KRR-only(EB-h), cnn2 (exp_enc2 2-seed cf), gall (delivered prior: gcf + krr), o:gall ; + wrong-truth control
import sys,os
sys.path.insert(0,'/home/user/work/exp_t3c')
from t3c import *
import c3; c3.C3='/home/user/work/exp_t3c/verify/'; VER=c3.C3
torch.set_num_threads(1)
m=sys.argv[1]; s=int(sys.argv[2]); rep=int(sys.argv[3]); VL=sys.argv[4].split(',') if len(sys.argv)>4 else ['w4','b5']
keep=[np.arange(4)]*4; keep[s]=np.array([r for r in range(4) if r!=rep])
d=np.load(f'/home/user/work/exp_t3c/gcf_{m}.npz'); gall=(d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
e=np.load(f'/home/user/work/exp_enc2/pred_{m}.npz'); cnn2=(e['w4_cnn2_cf'],e['b5_cnn2_cf'])
def mymet(LL,perm=None):
    LL=LL.numpy() if hasattr(LL,'numpy') else LL; t1=[];nl=[]
    for f in range(5):
        ix=np.flatnonzero(FOLDS==f); S=LL[np.ix_(ix,ix)]; tr=np.arange(len(ix)) if perm is None else perm[f]
        t1.append((S.argmax(1)==tr).mean()); best=1e9
        for T in (1,1.5,2,3):
            q=S/T; q=q-q.max(1,keepdims=True); lp=q-np.log(np.exp(q).sum(1,keepdims=True)); best=min(best,-lp[np.arange(len(ix)),tr].mean())
        nl.append(best)
    return 'top1 %.4f nll %.4f'%(np.mean(t1),np.mean(nl))
acc={}; tg=f'v{s}{rep}'
for v in VL:
    Z,mu,sd=view_Z(m,v); x=Z[s][:,rep].reshape(2748,-1); K=krr_cf(m,v,keep,tg); os.remove(VER+f'tmp/krrcf_{tg}_{m}_{v}.npy')
    for nm,cn,kr in (('krr',None,K),('cnn2',cnn2,K),('gall',gall,K),('o:gall',gall,None)):
        E=prior(m,v,keep,None,kr,sep=[cn] if cn is not None else None); LL=block_ll(m,s,keep,x,E,v); acc[nm]=acc.get(nm,0)+LL/len(VL)
        print(m,s+1,'rep',rep,v,f'{nm:8s}',mymet(LL),flush=True)
    import t3b as _T; _T._vz.clear()
r=np.random.default_rng(5); perm=[r.permutation((FOLDS==f).sum()) for f in range(5)]
for nm,L in acc.items(): print(m,s+1,'rep',rep,'SET','+'.join(VL),f'{nm:8s}',mymet(L),flush=True)
print(m,s+1,'rep',rep,'SET wrong-truth control gall',mymet(acc['gall'],perm),'(chance top1 %.4f)'%(5/2748),flush=True)
np.save(VER+f'tmp/wf_{m}_{s}_{rep}_gall_{"".join(VL)}.npy',acc['gall'].numpy().astype(np.float32))
