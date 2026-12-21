"""Regenerate the Task-3 deliverables of STREAM T3B:  /home/user/work/exp_t3b/t3_{mouse}_{s}.npz
   keys: LL float32 [2748 samples (cache order) x 2748 train chars], ids, assign (= mbr_hung, recommended train-char index per sample),
         hung, argmax, maxp (max Sinkhorn posterior), T (Sinkhorn temperature), views
   usage: python final.py [pred_dir]     pred_dir holds pred_{mouse}.npz with keys {w4,b5,b10}_cnn_cf (default /home/user/work/exp_enc/)
   Recipe (t3b.py): for each of 6 temporal views -> cross-fitted per-dim calibrated re-stack prior of [CNN, own Gabor-KRR at 4 penalties]
   -> per-unit block empirical-Bayes templates (16 training trials) -> shrunk full-covariance Gaussian LL; mean over views; Sinkhorn + mbr_hung.
   Runtime ~15-30 min on one (shared) core."""
from t3b import *
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
if __name__=='__main__':
    pdir=sys.argv[1] if len(sys.argv)>1 else ENC
    G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; ALL=[np.arange(4)]*4; T=1.5
    for m in MICE:
        cnn=cnn_heads(m,pdir+f'pred_{m}.npz'); LL=[0]*4; t0=time.time()
        for v in DEFVIEWS:
            Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; E=view_prior(m,v,ALL,cnn)         # same prior object for the 4 sessions
            for s in range(4):
                d=np.load(O+f't3_{m}_{s+1}.npz'); x=(vfeat(d['X'],v)-mu[s])/sd[s]
                LL[s]=LL[s]+view_ll(None,Z,nbv,s,ALL,x,E=E)/len(DEFVIEWS)
            print(m,'view',v,f'{time.time()-t0:.0f}s',flush=True)
        for s in range(4):
            ids=np.load(O+f't3_{m}_{s+1}.npz')['ids']; L=LL[s].numpy().astype(np.float32); assert np.isfinite(L).all() and L.shape==(2748,2748)
            hung=linear_sum_assignment(-L.astype(np.float64))[1]; o=DC.decide(L,G,mode='mbr_hung',T=T)
            np.savez(HERE+f't3_{m}_{s+1}.npz',LL=L,ids=ids,assign=o['assign'],hung=hung,argmax=L.argmax(1),maxp=o['maxp'].astype(np.float32),T=T,views=np.array(DEFVIEWS))
            print(m,s+1,'saved; maxp mean %.4f; assign==hung %.3f; perm %s'%(o['maxp'].mean(),(o['assign']==hung).mean(),len(set(o['assign']))==2748),flush=True)
