# fresh honest proxy on blocks/repeats the stream never used for selection: (mice1 s2 rep1), (mice2 s3 rep0), (mice1 s3 rep 0), (mice2 s2 rep 2)
# base / t3r1 (own prior) / t3b_k (KRR-only recipe); everything refit without the held-out repeat (z-score stats excepted, as disclosed)
# + leak test: replace the held-out trials inside the training tensors by garbage -> LL must be unchanged
# + row-shuffle test
import sys,time,os
sys.path.insert(0,'/home/user/work/exp_t3'); from a5 import *
import decide as DC
sys.path.insert(0,'/home/user/work/exp_t3b'); import lib as L3, t3b as TB
sys.path.insert(0,'/home/user/visual-bci-competition/baseline')
from src.ocf.ocf_native import score_image
torch.set_num_threads(1)
V='/home/user/work/exp_t3b/verify/'
G=glyphs(); Gf=G.astype(np.float32); NR=250; t=np.arange(2748); tot={}
BL=[('mice1',1,1),('mice2',2,0),('mice1',2,0),('mice2',1,2)]
which=[int(a) for a in sys.argv[1].split(',')]
for bi in which:
    m,s,rep=BL[bi]; t0=time.time()
    keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep); xraw=TB.raw_train(m)[s][:,rep]
    fn=V+f'LLk_{m}_{s}_{rep}.npy'
    if os.path.exists(fn): LLk=np.load(fn)
    else:
        Lv=TB.t3_ll2(m,s,keep,xraw,None,ret_views=True); LLk=(sum(Lv.values())/len(Lv)).numpy().astype(np.float32); np.save(fn,LLk)
        if bi==which[0]:
            # leak test on view b5: garbage in the held-out slot of the training tensor
            Z,mu,sd=TB.view_Z(m,'b5'); Z2=Z.copy(); Z2[s][:,rep]=np.random.default_rng(1).normal(size=Z2[s][:,rep].shape)*5+3
            TB._vz[(m,'b5')]=(Z2,mu,sd); Lg=TB.t3_ll2(m,s,keep,xraw,None,views=('b5',)); TB._vz[(m,'b5')]=(Z,mu,sd)
            print('LEAK TEST b5: max|LL - LL_garbage| =',float((Lg-Lv['b5']).abs().max()),' LL scale',float(Lv['b5'].std()),flush=True)
            p=np.random.default_rng(2).permutation(2748); Lp=TB.t3_ll2(m,s,keep,xraw[p],None,views=('b5',))
            print('SHUFFLE TEST b5: max|LL[p]-LL_shuf| =',float((Lv['b5'][p]-Lp).abs().max()),flush=True)
    print(m,s+1,rep,'t3b_k done',f'{time.time()-t0:.0f}s',flush=True)
    Zb=getZ(m,'base4'); LLb=RP.decode_task3(Zb,s,Zb[s][:,rep],cv,held_rep=rep)
    fn=V+f'LLr1_{m}_{s}_{rep}.npy'
    if os.path.exists(fn): LLr=np.load(fn)
    else: LLr=0.5*runE(m,s,rep,'base4',dict(nb=4),None)+0.5*runE(m,s,rep,'a5',dict(nb=5),None); LLr=np.asarray(LLr,dtype=np.float32); np.save(fn,LLr)
    print(m,s+1,rep,'r1 done',f'{time.time()-t0:.0f}s',flush=True)
    for nm,LL in (('base',LLb),('t3r1',LLr),('t3b_k',LLk)): print(m,s+1,rep,f'{nm:6s}',L3.fmt(L3.met(LL)),flush=True)
    asg={'base+hung':linear_sum_assignment(-np.asarray(LLb,dtype=np.float64))[1],'t3r1+hung':linear_sum_assignment(-LLr.astype(np.float64))[1],'t3r1+mbr_hung':DC.decide(LLr,G,mode='mbr_hung',T=1.5)['assign'],
         't3b_k+hung':linear_sum_assignment(-LLk.astype(np.float64))[1],'t3b_k+mbr_hung':DC.decide(LLk,G,mode='mbr_hung',T=1.5)['assign']}
    R=np.random.default_rng(1000+bi).permutation(2748)[:NR]; cache={}; res={}
    def sc(j,i):
        if (j,i) not in cache: cache[(j,i)]=score_image(Gf[j],Gf[i])
        return cache[(j,i)]
    for nm,a in asg.items():
        res[nm]=np.array([sc(int(a[r]),int(r)) for r in R]); d=res[nm]-res['base+hung']
        print(m,s+1,rep,f'{nm:15s} acc(all rows) {(a==t).mean():.4f}  official OCF {res[nm].mean():.2f}  paired vs base {d.mean():+.2f} +- {d.std()/np.sqrt(NR):.2f}',flush=True)
        tot.setdefault(nm,[]).append(res[nm].mean())
    for a,b in (('t3b_k+mbr_hung','t3r1+mbr_hung'),('t3b_k+hung','t3r1+hung'),('t3b_k+mbr_hung','t3b_k+hung')):
        d=res[a]-res[b]; print(m,s+1,rep,f'   {a} vs {b}: {d.mean():+.2f} +- {d.std()/np.sqrt(NR):.2f}',flush=True)
    np.savez(V+f'res_{m}_{s}_{rep}.npz',R=R,**{k.replace('+','_'):v for k,v in res.items()})
for k,v in tot.items(): print('MEAN OCF',k,np.round(np.mean(v),2))
