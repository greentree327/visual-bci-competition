"""Contrastive link score on real pairs, on top of the present score. usage: tr.py MOUSE TEST(s) TRAIN(s,s,..) CFG [key=val]"""
import time; from feat import *; import torch,torch.nn as nn,torch.nn.functional as F_; torch.set_num_threads(1); torch.manual_seed(0); t0=time.time()
def links(m,s): f=f'/dev/shm/i_full{m}_{m}_4.npy' if s==4 else f'/dev/shm/b_full_{m}_{s}.npy'; return np.load(f,mmap_mode='r')
def ordf(m,s): return f'ord_{m}_{s}.npz'
class Sess:
    def __init__(o,m,s,fx,fy,shuf=None,ck='old'):
        o.D=links(m,s); o.O=order(ordf(m,s),shuf); o.blk=blocks(o.D,o.O[1],o.O[2]); o.ck=clk(m,s,ck); o.w,e0,e1,q=rounds(o.O,o.blk,o.ck); n,i,j=np.nonzero(o.w>.05); o.wt=o.w[n,i,j].astype(np.float32); o.i=4*o.O[1][n]+i; o.j=4*o.O[2][n]+j
        f=feats(m,s); fl=lambda k:torch.tensor(np.concatenate([f[a].repeat(4,0) if a in('xm','ym') else f[a] for a in k],1)); o.x,o.y=fl(fx),fl(fy); print(m,s,'pairs',len(o.wt),'weight %.0f'%o.wt.sum(),'evidence clock rounds %.0f, refined %.0f'%(e0.sum(),e1.sum()),'cert %.2f'%q.max(1).mean(),f'{time.time()-t0:.0f}s',flush=True)
    def batch(o,B,g,rnd=None):
        p=g.choice(len(o.wt),min(B,len(o.wt)),replace=False,p=o.wt/o.wt.sum()) if min(B,len(o.wt))<np.count_nonzero(o.wt) else np.arange(len(o.wt)); i,j=o.i[p],o.j[p]; pr=torch.tensor(np.asarray(o.D[np.sort(np.unique(i))][:,:][:,j])[np.searchsorted(np.unique(i),i)].astype(np.float32)/10); ci,cj=torch.tensor(i//4),torch.tensor(j//4); bad=(cj[None]==cj[:,None])|(ci[None]==ci[:,None])|(ci[:,None]==cj[None]); bad.fill_diagonal_(False); return i,j,pr,bad
class Net(nn.Module):
    def __init__(s,nx,ny,U,k=24,h=0,do=.3,ud=.15):
        super().__init__(); s.U=U; s.ud=ud; mk=lambda n:nn.Sequential(nn.Dropout(do),nn.Linear(n*U,k)) if h==0 else nn.Sequential(nn.Dropout(do),nn.Linear(n*U,h),nn.GELU(),nn.Dropout(.4),nn.Linear(h,k)); s.f,s.g=mk(nx),mk(ny); s.a=nn.Parameter(torch.tensor(1.)); s.b=nn.Linear(ny*U,1); s.k=k
        for q in(s.f,s.g): nn.init.normal_(q[-1].weight,std=.01); nn.init.zeros_(q[-1].bias)
        nn.init.zeros_(s.b.weight)
    def emb(s,x,y):
        if s.training: mk=(torch.rand(1,1,s.U)>s.ud).float(); x,y=x*mk,y*mk
        return s.f(x.flatten(1)),s.g(y.flatten(1))
    def forward(s,x,y): u,v=s.emb(x,y); return u@v.T
def ce(q,bad): q=q.masked_fill(bad,-1e4); d=q.diag(); return .5*(2*d-torch.logsumexp(q,0)-torch.logsumexp(q,1))   # log posterior of the real partner, both directions
def ev(net,S,B=1500,reps=3):
    net.eval(); g=np.random.default_rng(5); G=[]
    with torch.no_grad():
        for _ in range(reps): i,j,pr,bad=S.batch(B,g); z=net(S.x[i],S.y[j]); G.append(torch.stack([ce(pr,bad),ce(net.a*pr+z,bad),ce(z,bad)]))
    net.train(); G=torch.cat(G,1); n=len(S.wt); d=G[1]-G[0]; return 'present %.3f new %.3f (gain %+.3f +- %.3f) alone %.3f'%(np.log(B)+G[0].mean(),np.log(B)+G[1].mean(),d.mean(),d.std()/min(len(d),S.wt.sum())**.5,np.log(B)+G[2].mean()),d.mean().item()
def train(TR,TE,U,ep=20,B=512,lr=1e-3,wd=.1,k=24,h=0,do=.3,ud=.15,log=True):
    net=Net(TR[0].x.shape[1],TR[0].y.shape[1],U,k,h,do,ud); g=np.random.default_rng(0); st=int(sum(s.wt.sum() for s in TR)/B)*ep; o=torch.optim.AdamW([{'params':[*net.f.parameters(),*net.g.parameters()],'lr':lr,'weight_decay':wd},{'params':[net.a],'lr':2e-3,'weight_decay':0}]); sch=torch.optim.lr_scheduler.OneCycleLR(o,[lr,2e-3],total_steps=st+1); tot=0; best=[]
    for t in range(st):
        S=TR[t%len(TR)]; i,j,pr,bad=S.batch(B,g); l=-ce(net.a*pr+net(S.x[i],S.y[j]),bad).mean(); o.zero_grad(); l.backward(); o.step(); sch.step(); tot+=l.item()
        if (t+1)%(st//5)==0: 
            if log: print(f'  step {t+1}/{st} train {np.log(B)-tot/(st//5):.3f} a {net.a.item():.2f} |',' | '.join(ev(net,s)[0] for s in TE),f'{time.time()-t0:.0f}s',flush=True)
            tot=0
    return net
if __name__=='__main__':
    m,te,trn=sys.argv[1],[int(x) for x in sys.argv[2].split(',')],[int(x) for x in sys.argv[3].split(',')]; U=UN[m]; FX,FY=('xr','xm','xraw'),('yr','yraw'); SH=None if 'SHUF' not in os.environ else 1
    S={s:Sess(m,s,FX,FY) for s in te+trn}
    for cfg in sys.argv[4:]:
        kw={a:(float(b) if '.' in b or 'e' in b else int(b)) for a,b in (x.split('=') for x in cfg.split(',') if x)}; print(cfg,flush=True); train([S[s] for s in trn],[S[s] for s in te],U,**kw)
