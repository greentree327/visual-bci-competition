"""Regenerate the Task-3 deliverables of STREAM T3C:  /home/user/work/exp_t3c/t3_{mouse}_{s}.npz
   keys: LL float32 [2748 samples (cache order) x 2748 train chars], ids, assign (recommended train-char index per sample = RULE at T),
         hung, argmax, mbr_hung, maxp (max Sinkhorn posterior at T), T, views, rule, prior
   usage: python final.py [views=w4,b5,...]     env TSINK (default 1.5), RULE (mbr_hung|hung|argmax, default mbr_hung)   (1 thread, ~20-40 min)
   Recipe (t3c.py): per view, prior = per-unit-bin ridge re-stack (cross-fitted over the 5 char folds, targets = 4-trial means) of
       [GPU cross-fitted CNN ensemble gcf_{mouse}.npz (40 position-aware CNNs, each glyph predicted by models that never saw it),
        own cross-fitted Gabor-KRR at 4 penalties]
     -> hierarchical per-unit block empirical Bayes (templates_h: unit signal covariances pooled over units, 16 training trials)
     -> shrunk full-covariance Gaussian single-trial LL; mean over the six temporal views; Sinkhorn posterior -> decision.
   In-sample (all-char) CNNs are NOT used: honestly validated they add nothing on top of the cross-fitted ensemble (results.md)."""
from t3c import *
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
def gcf(m):
    d=np.load(C3+f'gcf_{m}.npz'); assert (d['folds']==FOLDS).all() and d['covered'].all(); return (d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
if __name__=='__main__':
    views=tuple(sys.argv[1].split(',')) if len(sys.argv)>1 else DEFVIEWS; T=float(os.environ.get('TSINK','1.5')); rule=os.environ.get('RULE','mbr_hung')
    G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; ALL=[np.arange(4)]*4
    for m in MICE:
        cnn=gcf(m); LL=[0]*4; t0=time.time()
        for v in views:
            Z,mu,sd=view_Z(m,v); E=prior(m,v,ALL,None,krr_cf(m,v,ALL,'all'),sep=[cnn])
            for s in range(4):
                d=np.load(O+f't3_{m}_{s+1}.npz'); x=(vfeat(d['X'],v)-mu[s])/sd[s]; LL[s]=LL[s]+block_ll(m,s,ALL,x,E,v)/len(views)
            import t3b as _T; _T._vz.clear(); print(m,'view',v,f'{time.time()-t0:.0f}s',flush=True)
        for s in range(4):
            ids=np.load(O+f't3_{m}_{s+1}.npz')['ids']; L=LL[s].numpy().astype(np.float32); assert np.isfinite(L).all() and L.shape==(2748,2748)
            hung=linear_sum_assignment(-L.astype(np.float64))[1]; o=DC.decide(L,G,mode='mbr_hung',T=T)
            P=DC.sinkhorn_posterior(L,T); am=P.argmax(1); asg={'mbr_hung':o['assign'],'hung':hung,'argmax':am}[rule]
            np.savez(C3+f't3_{m}_{s+1}.npz',LL=L,ids=ids,assign=asg,hung=hung,argmax=am,mbr_hung=o['assign'],maxp=P.max(1).astype(np.float32),T=T,
                     views=np.array(views),rule=rule,prior=np.array('restack[gcf (GPU cf CNN x40), krr4] + EB-h'))
            print(m,s+1,'saved; maxp mean %.4f; assign==hung %.3f; perm %s'%(P.max(1).mean(),(asg==hung).mean(),len(set(asg.tolist()))==2748),flush=True)
