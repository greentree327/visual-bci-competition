# honest 2748-way hold-out-repeat-3 proxy with the OFFICIAL scorer: every fitted quantity excludes the held-out repeat (no exp_enc predictions used).
#  base     : baseline pipeline (run_pipeline.decode_task3) + Hungarian
#  t3r1     : exp_t3 round-1 likelihood with its own honest prior (w4+b5, block EB, shared Gabor-KRR prior) + mbr_hung
#  t3b_k    : this stream, KRR-only variant of the final recipe (6 views, per-dim calibrated re-stack of own KRR x4) + mbr_hung
import sys,time
sys.path.insert(0,'/home/user/work/exp_t3'); from a5 import *      # exp_t3 code (sets 1 thread)
import decide as DC
sys.path.insert(0,'/home/user/visual-bci-competition/baseline')
from src.ocf.ocf_native import score_image
HERE='/home/user/work/exp_t3b/'
G=glyphs(); Gf=G.astype(np.float32); NR=int(sys.argv[1]) if len(sys.argv)>1 else 400; rep=3; t=np.arange(2748)
import lib as L3
tot={}
for m,s in (('mice1',0),('mice1',3),('mice2',0),('mice2',3)):
    Zb=getZ(m,'base4'); LLb=RP.decode_task3(Zb,s,Zb[s][:,rep],cv,held_rep=rep)
    fn=HERE+f'proxyLL_r1_{m}_{s}_{rep}.npy'
    if os.path.exists(fn): LLr=np.load(fn)
    else: LLr=0.5*runE(m,s,rep,'base4',dict(nb=4),None)+0.5*runE(m,s,rep,'a5',dict(nb=5),None); np.save(fn,LLr.astype(np.float32))
    LLk=np.load(HERE+f'proxyLL_k_{m}_{s}_{rep}.npy')
    asg={'base+hung':linear_sum_assignment(-LLb)[1],'t3r1+mbr_hung':DC.decide(LLr,G,mode='mbr_hung',T=1.5)['assign'],'t3b_k+hung':linear_sum_assignment(-LLk.astype(np.float64))[1],'t3b_k+mbr_hung':DC.decide(LLk,G,mode='mbr_hung',T=1.5)['assign']}
    for nm,LL in (('base',LLb),('t3r1',LLr),('t3b_k',LLk)): print(m,s+1,f'{nm:6s}',L3.fmt(L3.met(LL)),flush=True)
    R=np.random.default_rng(7).permutation(2748)[:NR]; cache={}; res={}
    def sc(j,i):
        if (j,i) not in cache: cache[(j,i)]=100.0 if j==i and False else score_image(Gf[j],Gf[i])
        return cache[(j,i)]
    for nm,a in asg.items():
        res[nm]=np.array([sc(int(a[r]),int(r)) for r in R]); d=res[nm]-res['base+hung']
        print(m,s+1,f'{nm:15s} acc(all rows) {(a==t).mean():.4f}  official OCF {res[nm].mean():.2f} (se {res[nm].std()/np.sqrt(NR):.2f})  paired vs base {d.mean():+.2f} +- {d.std()/np.sqrt(NR):.2f}',flush=True)
        tot.setdefault(nm,[]).append(res[nm].mean())
    d=res['t3b_k+mbr_hung']-res['t3r1+mbr_hung']; print(m,s+1,f'   t3b_k vs t3r1 (both mbr_hung): {d.mean():+.2f} +- {d.std()/np.sqrt(NR):.2f}',flush=True)
for k,v in tot.items(): print('MEAN OCF',k,np.round(np.mean(v),2))
