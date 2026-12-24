"""Canonical directions of real pairs (within-round covariance, weights without the pair's own link), then a small gate learned contrastively against same-round negatives.
usage: cc.py MOUSE TEST TRAIN,.. ; K, LAM env"""
import sys,time,com; from feat import *; import torch; torch.set_num_threads(1); t0=time.time(); K=int(os.environ.get('K','40')); LAM=float(os.environ.get('LAM','.2')); CKK=os.environ.get('CKK','old')
def links(m,s): f=f'/dev/shm/i_full{m}_{m}_4.npy' if s==4 else f'/dev/shm/b_full_{m}_{s}.npy'; return np.load(f,mmap_mode='r')
P=lambda *a:print(*a,f'[{time.time()-t0:.0f}s]',flush=True)
def fx(m,s,kind='train'):
    f=feats(m,s,kind); av=lambda k,ix:[f[k][:,list(q)].mean(1) for q in ix]; x=np.concatenate(av('xr',[(0,),(1,2),(3,4),(5,6)])+[v.repeat(4,0) for v in av('xm',[(1,2),(3,4),(5,6)])],1); y=np.concatenate(av('yr',[(0,1),(2,3),(4,5),(6,7)])+av('yraw',[(0,1),(2,3)]),1); z=lambda q:(q-q.mean(0))/(q.std(0)+1e-3); return z(x).astype(np.float32),z(y).astype(np.float32)
class S:
    def __init__(o,m,s,shuf=None):
        o.D=links(m,s); o.O=order(f'ord_{m}_{s}.npz',shuf); o.blk=blocks(o.D,o.O[1],o.O[2]); o.ck=clk(m,s,CKK); o.w,e0,e1,o.q=rounds(o.O,o.blk,o.ck); o.w0=com.W0; n,i,j=np.nonzero(o.w0>.03); o.v=o.w0[n,i,j]; o.I=4*o.O[1][n]+i; o.J=4*o.O[2][n]+j; o.r=o.O[0][n]; n,i,j=np.nonzero(o.w>.05); o.wt=o.w[n,i,j]; o.i=4*o.O[1][n]+i; o.j=4*o.O[2][n]+j; o.rr=o.O[0][n]; P(m,s,'pairs %.0f, evidence %.0f %.0f'%(o.wt.sum(),e0.sum(),e1.sum()))
        c=f'/dev/shm/i_x_{m}_{s}.npz'
        if not os.path.exists(c): x,y=fx(m,s); np.savez(c,x=x.astype(np.float16),y=y.astype(np.float16)); del x,y
        z=np.load(c); o.x,o.y=z['x'].astype(np.float32),z['y'].astype(np.float32)
    def cross(o,x,y):   # within-round weighted cross-covariance numerator, denominator
        C=0
        for r in range(5):
            k=o.r==r; v=o.v[k][:,None]; X,Y=x[o.I[k]]*v,y[o.J[k]]; C=C+X.T@Y-np.outer(X.sum(0),(Y*v).sum(0))/v.sum()
        return C,(o.v**2).sum()
def isq(C,l): C=(1-l)*C+l*np.eye(len(C))*np.trace(C)/len(C); e,V=np.linalg.eigh(C); return (V/np.sqrt(e))@V.T
def canon(TR,K):
    n=sum(len(s.x) for s in TR); Wx=isq(sum(s.x.T@s.x for s in TR)/n,LAM); Wy=isq(sum(s.y.T@s.y for s in TR)/n,LAM); Cs=[s.cross(s.x@Wx,s.y@Wy) for s in TR]; C=sum(c for c,_ in Cs)/sum(d for _,d in Cs); U_,sv,Vt=np.linalg.svd(C,full_matrices=False); 
    if len(Cs)>1: P('info by across-session products: %.3f nats per link'%np.mean([(Cs[a][0]*Cs[b][0]).sum()/Cs[a][1]/Cs[b][1]/2 for a in range(len(Cs)) for b in range(a)]))
    return Wx@U_[:,:K],Wy@Vt[:K].T,sv[:K]
def rho(s,A,B): x,y=s.x@A,s.y@B; x=x/x.std(0); y=y/y.std(0); C,d=s.cross(x,y); return np.diag(C)/d
def batches(s,B,g,r):
    k=np.nonzero(s.rr==r)[0]; p=g.choice(k,min(B,len(k)//2),replace=False,p=s.wt[k]/s.wt[k].sum()); i,j=s.i[p],s.j[p]; u,inv=np.unique(i,return_inverse=True); pr=torch.tensor(np.asarray(s.D[u])[inv][:,j].astype(np.float32)/10); ci,cj=torch.tensor(i//4),torch.tensor(j//4); bad=(cj[None]==cj[:,None])|(ci[None]==ci[:,None])|(ci[:,None]==cj[None]); bad.fill_diagonal_(False); return i,j,pr,bad
def ce(q,bad): q=q.masked_fill(bad,-1e4); d=q.diag(); return .5*(2*d-torch.logsumexp(q,0)-torch.logsumexp(q,1))
class Gate:
    def __init__(g,K,sv): g.a=torch.tensor(1.,requires_grad=True); g.c=torch.tensor(np.clip(sv,0,.6)*.3,dtype=torch.float32,requires_grad=True); g.h=torch.zeros(2,K,requires_grad=True); g.p=[g.a,g.c,g.h]
    def __call__(g,u,v,pr): return g.a*pr+(u*g.c)@v.T-(u*u@g.h[0].abs())[:,None]-(v*v@g.h[1].abs())
def proj(s,A,B): f=lambda q:torch.tensor(np.clip(q/q.std(0),-4,4),dtype=torch.float32); return f(s.x@A),f(s.y@B)
def test(G,s,uv,n=2):
    g=np.random.default_rng(7); o=[]
    with torch.no_grad():
        for _ in range(n):
            for r in range(5): i,j,pr,bad=batches(s,500,g,r); o.append(torch.stack([ce(pr,bad),ce(G(uv[0][i],uv[1][j],pr),bad)]))
    o=torch.cat(o,1); d=o[1]-o[0]; return 'present %.3f new %.3f gain %+.3f +- %.3f'%(np.log(500)+o[0].mean(),np.log(500)+o[1].mean(),d.mean(),d.std()/len(d)**.5*n**.5)
def fit(Ss,uvs,sv,K,st=400,l2=.002):
    G=Gate(K,sv); o=torch.optim.Adam([{'params':[G.a,G.c],'lr':5e-3},{'params':[G.h],'lr':2e-3}]); g=np.random.default_rng(1)
    for t in range(st): z=t%len(Ss); i,j,pr,bad=batches(Ss[z],400,g,t//len(Ss)%5); l=-ce(G(uvs[z][0][i],uvs[z][1][j],pr),bad).mean()+l2*G.c.abs().sum(); o.zero_grad(); l.backward(); o.step()
    return G
if __name__=='__main__':
    m,te,tr=sys.argv[1],int(sys.argv[2]),[int(x) for x in sys.argv[3].split(',')]; SS={s:S(m,s) for s in tr+[te]}
    # gates: fitted on projections learned WITHOUT that session
    uv=[]; 
    for s in tr: A,B,sv=canon([SS[q] for q in tr if q!=s],K); P('left-out',s,'corr',np.round(rho(SS[s],A,B)[:K:max(1,K//12)],3)); uv.append(proj(SS[s],A,B))
    G=fit([SS[s] for s in tr],uv,sv,K); P('gate a %.2f c'%G.a.item(),np.round(G.c.detach().numpy()[:12],2))
    for z,s in enumerate(tr): P('train sess (projection held out)',s,test(G,SS[s],uv[z]))
    A,B,sv=canon([SS[q] for q in tr],K); T_=proj(SS[te],A,B); P('TEST corr',np.round(rho(SS[te],A,B)[:K:max(1,K//12)],3)); P('TEST',test(G,SS[te],T_))
