"""Learned matching: score(x,c) = -tau/2 |f(x)-g(T_c)|^2, f/g = identity + MLP on whitened features (step 0 = the Gaussian likelihood of the pipeline).
Trained on sessions 1-3 (cross-fitted templates, no own-session trial in a template), tested on unseen session 4 with the label-free template. usage: lm.py MOUSE ARM(real|syn|both) STEPS SEED"""
import sys,time; m,arm,STEPS,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); view=sys.argv[5]; SF='' if view=='b5' else '_'+view; sys.argv=[sys.argv[0],m]
src=open('/home/user/work/exp_hb/comb.py').read().split("def V(arm")[0]; exec(src); import torch.nn as nn, torch.nn.functional as Fn
torch.set_num_threads(1); torch.manual_seed(seed); sys.path.insert(0,'/home/user/work/exp_enc'); from common import load_train, noise_cov
P2='/home/user/work/exp_t2c/'; g_=np.load(P2+f'cache/g2_{m}_3.npz'); p=np.load(P2+f'cache/prep_{m}_3_gpu_blind{SF}.npz'); Z=load_train(m,view)[0]; N=2748; D=Z.shape[-1]
cf_=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz')[view+'_cnn2_cf'].astype(float); Y=Z.mean(2).astype(float); V_=np.stack([Z[k].var(1,ddof=1).mean(0) for k in range(4)]); cen=lambda a:a-a.mean(0)
def eb(E_t,Es,ks):   # E_t + G * mean residual of sessions ks
    r=np.stack([cen(Y[k]-Es[j]) for j,k in enumerate(ks)]); pr=[(a,b) for a in range(len(ks)) for b in range(a)]; t2=np.maximum(np.mean([(r[a]*r[b]).mean(0) for a,b in pr],0),0); s=V_[ks].mean(0)/(4*len(ks)); return cen(E_t+t2/(t2+s)*r.mean(0))
TS=[eb(cf_[s],[cf_[k] for k in range(3) if k!=s],[k for k in range(3) if k!=s]) for s in range(3)]
Es=p['own'].astype(float); Et=p['E'][:3].mean(0).astype(float)
if view=='b5': Es=.8*Es+.2*g_['ridge_src']; Et=.8*Et+.2*g_['ridge_t']
TS.append(eb(Et,Es,[0,1,2]))
def wh(s,K):
    C=noise_cov(Z[s]); e,U_=torch.linalg.eigh(torch.tensor((.5*C+.5*np.diag(np.diag(C)))/K+np.diag(p['h']))); return ((U_/e.sqrt())@U_.T).float()
W=[wh(s,4) for s in range(4)]; X=[torch.tensor(Z[s]) for s in range(4)]; T=[torch.tensor(t).float() for t in TS]; TW=[T[s]@W[s] for s in range(4)]; RES=[X[s]-X[s].mean(1,keepdim=True) for s in range(3)]
class R(nn.Module):
    def __init__(s,d,h=768,pd=.5):
        super().__init__(); s.a=nn.Linear(d,h); s.b=nn.Linear(h,d); s.d=nn.Dropout(pd); nn.init.zeros_(s.b.weight); nn.init.zeros_(s.b.bias); s.g=nn.Parameter(torch.ones(d))
    def forward(s,x): return x*s.g+s.b(s.d(Fn.gelu(s.a(s.d(x)*.6))))
f,g=R(D),R(D); tau=nn.Parameter(torch.tensor(-1.0)); opt=torch.optim.AdamW([*f.parameters(),*g.parameters(),tau],3e-4,weight_decay=.1); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-4,total_steps=STEPS,pct_start=.1)
def sc(xw,tw): a,b=f(xw),g(tw); return tau.exp()*(a@b.T-.5*(b*b).sum(1)[None]-.5*(a*a).sum(1)[:,None])
def batch(B=192):
    s=int(torch.randint(3,(1,))); c=torch.randperm(N)[:B]
    real=X[s][c].mean(1); k=torch.randint(2,5,(B,1,1)); pm=torch.rand(B,4,1).argsort(1); keep=(pm<k).float(); real=(X[s][c]*keep).sum(1)/keep.sum(1)      # random 2-4 of the 4 trials
    j=torch.randint(N,(B,4)); r=torch.randint(4,(B,4)); syn=T[s][c]+(RES[s][j,r]*(4/3)**.5).mean(1)+torch.randn(B,D)*torch.tensor(p['h']).float().sqrt()           # template + 4 real residuals of other glyphs + model error
    u=torch.rand(B,1)<{'real':1.,'syn':0.,'both':.5}[arm]; return s,c,torch.where(u,real,syn)
xt=X[3].mean(1)@W[3]; t0=time.time()
def ev(it):
    f.eval(); g.eval()
    with torch.no_grad(): L=sc(xt,TW[3]); L=L-L.max(1,keepdim=True).values
    print(f'{m} {arm} s{seed} step {it} alone nll {nll(L):.3f} 1-1 {hits(L).mean():.4f}',f'{time.time()-t0:.0f}s',flush=True); np.save(f'E_{m}_{view}_{arm}_{seed}_{it}.npy',L.numpy().astype(np.float16)); f.train(); g.train(); return L
torch.set_grad_enabled(True); ev(0); tl=0
for it in range(1,STEPS+1):
    s,c,x=batch(); neg=torch.randperm(N); mk=torch.ones(N,dtype=torch.bool); mk[c]=False; cd=torch.cat([c,neg[mk[neg]][:1024-len(c)]]); l=Fn.cross_entropy(sc(x@W[s],TW[s][cd]),torch.arange(len(c))); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_([*f.parameters(),*g.parameters()],1.); opt.step(); sch.step(); tl+=l.item()
    if it%(STEPS//3)==0: print('  train ce %.3f'%(tl/(STEPS//3)),'tau %.3f'%tau.exp().item()); tl=0; L=ev(it)
