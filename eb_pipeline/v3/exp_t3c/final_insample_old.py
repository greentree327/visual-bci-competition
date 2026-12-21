"""Regenerate the Task-3 deliverables of STREAM T3C:  /home/user/work/exp_t3c/t3_{mouse}_{s}.npz
   keys: LL float32 [2748 samples (cache order) x 2748 train chars], ids, assign (recommended train-char index per sample), hung, argmax,
         mbr_hung, maxp (max Sinkhorn posterior at T), T, views, models
   usage: python final.py [views=w4,b5,...]     (run from any cwd; 1 thread; ~15-25 min)
   Recipe (t3c.py): prior per view = per-dim re-stack of [mean of IN-SAMPLE all-char position-aware CNNs, own cross-fitted Gabor-KRR x4]
   -> hierarchical per-unit block EB templates (16 training trials) -> shrunk full-covariance Gaussian LL; mean over views; Sinkhorn decision.
   In-sample models used: every file found by members() (exp_enc2 all-char model, exp_enc3 all-char and repeat-blind models, exp_t3c
   repeat-blind models).  Task-3 chars are seen chars, so in-sample models are legitimate; the honest proxies (p2.py) use repeat-blind ones only."""
from t3c import *
import glob
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
def members(m):
    out={}
    d=np.load(f'/home/user/work/exp_enc2/s5in_{m}.npz'); out['enc2:p1_f-1_s0']=(d['w4_own'],d['b5_own'])
    for f in sorted(glob.glob('/home/user/work/exp_enc3/raw/*_s*.npz')):
        nm=os.path.basename(f)[:-4]
        if nm.startswith('nos4'): continue                        # session-blind models: readout of session 4 untrained
        d=np.load(f)
        if f'{m}_w4_in' in d.files: out['enc3:'+nm]=(d[f'{m}_w4_in'],d[f'{m}_b5_in'])
    for f in sorted(glob.glob(C3+'raw/*_f-1_s*.npz')):
        d=np.load(f); out['t3c:'+os.path.basename(f)[:-4]]=(d[f'all_{m}_w4'],d[f'all_{m}_b5'])
    keep={}                                                       # drop duplicates (same model published twice under different names)
    for k,v in out.items():
        if all(np.corrcoef(v[1][0,::7].ravel(),u[1][0,::7].ravel())[0,1]<0.9995 for u in keep.values()): keep[k]=v
        else: print('   duplicate model skipped:',k,flush=True)
    return keep
if __name__=='__main__':
    views=tuple(sys.argv[1].split(',')) if len(sys.argv)>1 else DEFVIEWS; T=float(os.environ.get('TSINK','1.5'))
    G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; ALL=[np.arange(4)]*4
    for m in MICE:
        mem=members(m); cnn=(sum(v[0] for v in mem.values())/len(mem),sum(v[1] for v in mem.values())/len(mem)); LL=[0]*4; t0=time.time()
        print(m,'in-sample models:',list(mem),flush=True)
        for v in views:
            Z,mu,sd=view_Z(m,v); E=prior(m,v,ALL,cnn,krr_cf(m,v,ALL,'all'))
            for s in range(4):
                d=np.load(O+f't3_{m}_{s+1}.npz'); x=(vfeat(d['X'],v)-mu[s])/sd[s]; LL[s]=LL[s]+block_ll(m,s,ALL,x,E,v)/len(views)
            import t3b as _T; _T._vz.clear(); print(m,'view',v,f'{time.time()-t0:.0f}s',flush=True)
        for s in range(4):
            ids=np.load(O+f't3_{m}_{s+1}.npz')['ids']; L=LL[s].numpy().astype(np.float32); assert np.isfinite(L).all() and L.shape==(2748,2748)
            hung=linear_sum_assignment(-L.astype(np.float64))[1]; o=DC.decide(L,G,mode='mbr_hung',T=T)
            P=DC.sinkhorn_posterior(L,T); am=P.argmax(1); rule=os.environ.get('RULE','mbr_hung'); asg={'mbr_hung':o['assign'],'hung':hung,'argmax':am}[rule]
            np.savez(C3+f't3_{m}_{s+1}.npz',LL=L,ids=ids,assign=asg,hung=hung,argmax=am,mbr_hung=o['assign'],maxp=P.max(1).astype(np.float32),T=T,
                     views=np.array(views),models=np.array(list(mem)),rule=rule)
            print(m,s+1,'saved; maxp mean %.4f; assign==hung %.3f; perm %s'%(P.max(1).mean(),(asg==hung).mean(),len(set(asg.tolist()))==2748),flush=True)
