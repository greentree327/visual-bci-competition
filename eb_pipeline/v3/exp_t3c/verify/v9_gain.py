# verifier (round 2): paired t3c-vs-t3b RECIPE gain on fresh held-out rows, within-fold (~550-way) proxy, official scorer.
#  hold out repeat `rep` of session s only (fresh (s,rep) pairs, never used by the stream or the earlier verifier run); rows SHUFFLED before scoring.
#  arm B = exp_t3b delivered recipe (exp_enc2 2-seed cnn2_cf + KRR4 re-stack, t3b EB `templates`, six views; t3b code path)
#  arm C = exp_t3c delivered recipe (GPU cf-40 + KRR4 re-stack, hierarchical EB, six views; t3c code path)
#  decision inside each char fold: Sinkhorn T=1.5 + mbr_hung (U = cached utility restricted to the fold) and argmax; official score_image on NR sampled rows.
# usage: v9_gain.py mouse s rep NR
import sys,os
sys.path.insert(0,'/home/user/work/exp_t3c')
from t3c import *
import t3b as TB
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
sys.path.insert(0,'/home/user/visual-bci-competition/baseline'); from src.ocf.ocf_native import score_image
torch.set_num_threads(2)
m=sys.argv[1]; s=int(sys.argv[2]); rep=int(sys.argv[3]); NR=int(sys.argv[4]); U_=MICE[m]
keep=[np.arange(4)]*4; keep[s]=np.array([r for r in range(4) if r!=rep])
d=np.load(f'/home/user/work/exp_t3c/gcf_{m}.npz'); gall=(d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
cnnB=TB.cnn_heads(m,f'/home/user/work/exp_enc2/pred_{m}.npz'); assert set(cnnB)=={'w4','b5'}
rng=np.random.default_rng(1000*s+10*rep+(m=='mice2')); p=rng.permutation(2748); LB=0; LC=0; t0=time.time()
for v in DEFVIEWS:
    Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); x=Zd[s][:,rep][p]; K=OWN.own_krr(Z,keep,K4)
    c=cnnB[v] if v in cnnB else TB.restack(np.concatenate([cnnB[f].reshape(4,2748,U_,-1) for f in ('w4','b5')],-1),Z,nbv,keep,lam=30.)
    EB_=TB.restack(np.concatenate([c[...,None],K],-1),Zd,1,keep,lam=1.0); LB=LB+TB.view_ll(None,Z,nbv,s,keep,x,E=EB_)/len(DEFVIEWS)
    LC=LC+block_ll(m,s,keep,x,prior(m,v,keep,None,K,sep=[gall]),v)/len(DEFVIEWS); TB._vz.clear()
print(m,s+1,'rep',rep,'LL done %.0fs'%(time.time()-t0),flush=True)
Gi=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; Gf=Gi.astype(np.float32); Uf=np.load('/home/user/work/exp_t3/U.npy').astype(np.float32)
res={}
for nm,L in (('B',LB.numpy()),('C',LC.numpy())):
    A={'mbr_hung':np.zeros(2748,int),'argmax':np.zeros(2748,int)}; t1=[];nl=[]; tp=[]
    for f in range(5):
        ix=np.flatnonzero(FOLDS==f); rows=np.flatnonzero(FOLDS[p]==f); S=L[np.ix_(rows,ix)].astype(np.float32); tr=np.searchsorted(ix,p[rows])
        P=DC.sinkhorn_posterior(S,1.5); A['argmax'][rows]=ix[P.argmax(1)]; A['mbr_hung'][rows]=ix[DC.decide(S,Gi[ix],mode='mbr_hung',T=1.5,U=Uf[np.ix_(ix,ix)])['assign']]
        t1.append((S.argmax(1)==tr).mean()); q=S/1.5; q=q-q.max(1,keepdims=True); lp=q-np.log(np.exp(q).sum(1,keepdims=True)); nl.append(-lp[np.arange(len(rows)),tr].mean()); tp.append(P[np.arange(len(rows)),tr].mean())
    res[nm]=A; print(m,s+1,'rep',rep,nm,'top1 %.4f nll(T1.5) %.4f true-post %.4f | acc mbr_hung %.4f argmax %.4f'%(np.mean(t1),np.mean(nl),np.mean(tp),(A['mbr_hung']==p).mean(),(A['argmax']==p).mean()),flush=True)
R=rng.permutation(2748)[:NR]; out={}
for k in ('mbr_hung','argmax'):
    sc={}
    for nm in 'BC':
        a=res[nm][k]; sc[nm]=np.array([100.0 if a[r]==p[r] else score_image(Gf[a[r]],Gf[p[r]]) for r in R])
    dlt=sc['C']-sc['B']; out[k+'_B']=sc['B']; out[k+'_C']=sc['C']
    print(m,s+1,'rep',rep,f'{k:9s} official({NR}) B(t3b) %.2f+-%.2f  C(t3c) %.2f+-%.2f  paired C-B %+.2f +- %.2f | assign agree B/C all rows %.3f'%(sc['B'].mean(),sc['B'].std()/np.sqrt(NR),sc['C'].mean(),sc['C'].std()/np.sqrt(NR),dlt.mean(),dlt.std()/np.sqrt(NR),(res['B'][k]==res['C'][k]).mean()),flush=True)
# wrong-truth control: score C's mbr_hung against a re-shuffled truth
a=res['C']['mbr_hung']; q=rng.permutation(2748); print(m,s+1,'rep',rep,'wrong-truth control acc %.4f (chance within fold %.4f)'%((a==p[q]).mean(),1/550),flush=True)
np.savez(f'/home/user/work/exp_t3c/verify/g_{m}_{s}_{rep}.npz',R=R,**out)
