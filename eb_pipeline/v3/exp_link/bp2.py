"""Chain message passing with a slow state carried along each chain (scalar Kalman filter per state axis).
states(c,mm): per training/grouped trial o (activity 40-250, unit variance axes), v (same with what 0-40 ms explains removed), cj = within-trial shared variance per axis."""
import numpy as np,torch,time; N=2748
T=lambda q:torch.tensor(np.asarray(q,np.float32))
def states(c,U,r=24):
    n=4*N; x_=c[:n]
    def rs(a,z): x=np.sqrt(x_[...,z]-x_[...,a]+.375).astype(np.float32).reshape(N,4,U); e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U)); return (e-e.mean(0))/e.std(0)
    e0,e1,e2,f=rs(0,40),rs(40,110),rs(180,250),rs(40,250); B=torch.linalg.solve(e0.T@e0+2000*torch.eye(U),e0.T@f); y=f-e0@B; y=y/y.std(0); sh=lambda C:.8*C+.2*torch.diag(torch.diag(C)); Cx=sh(f.T@f/n); C=(e1.T@e2+e2.T@e1)/2/n; Li=torch.linalg.inv(torch.linalg.cholesky(Cx)); ev,V=torch.linalg.eigh(Li@C@Li.T); W=Li.T@V[:,-r:].flip(1); cj=ev[-r:].flip(0).clamp(1e-4,.9); o=f@W; v=y@W; return (o/o.std(0)).clamp(-5,5),(v/v.std(0)).clamp(-5,5),cj
def chainbp2(S,LL,ST,rho=.6,phi=.9,top=48,nz=8,iters=8,damp=.5,verbose=True,cap=6.,gain=1.,cb=None):
    """rho x cj = state variance per axis (total variance 1), phi = correlation of the state per trial step"""
    t0=time.time(); pri=np.log(5/N); S=S.clone(); S.fill_diagonal_(-50); m=torch.zeros(N,N,dtype=torch.bool); m.scatter_(1,S.topk(top,1)[1],True); m.scatter_(0,S.topk(top,0)[1],True); a,b=torch.where(m); E=len(a); D=len(LL); s0=S[a,b]; off=torch.arange(4); M=torch.ones(D,E,5,5)
    for d,l in enumerate(LL): M[d,:,:4,:4]=l[(4*a[:,None]+off)[:,:,None],(4*b[:,None]+off)[:,None,:]].float().clamp(max=12).exp()
    pair=M.mean((2,3)); r=ST[0][0].shape[1]; pd=lambda x:torch.cat([x.view(N,4,r),torch.zeros(N,1,r)],1); OB=[(pd(o),pd(v),rho*cj) for o,v,cj in ST]   # fifth trial unseen
    def lists(x): o=torch.argsort(x,stable=True); c=torch.bincount(x,minlength=N); L=torch.full((N,c.max().item()),-1); st=torch.cumsum(c,0)-c; L[x[o],torch.arange(E)-st[x[o]]]=o; return L
    IN,OUT=lists(b),lists(a); msg=[torch.full((D,E,5),.2),torch.full((D,E,5),.2)]; mu=[None,None]; mf=[torch.zeros(E),torch.zeros(E)]
    # initial filtered state of the head (forward) / tail (backward) trial: own observation only
    def prob(x):
        p=torch.sigmoid(x+pri)
        for _ in range(3): p=p/(torch.zeros(N).index_add_(0,a,p)/5).clamp(min=1)[a]; p=p/(torch.zeros(N).index_add_(0,b,p)/5).clamp(min=1)[b]
        return p
    pm=[torch.zeros(D,E,r),torch.zeros(D,E,r)]; pv=[torch.stack([ob[2].expand(E,r) for ob in OB]).clone() for _ in (0,1)]   # state prediction AT the shared trial's position before seeing it: mean, variance (prior = no upstream)
    # for edge e the stored quantities describe the state at the trial of its far end (head for forward), predicted from everything on the near side
    def upd(mn,vr,ob,av): K=vr/(vr+1-av); return mn+K*(ob-mn),vr*(1-K)
    def sweep(w_):
        fwd=w_==0; nb=IN if fwd else OUT; node=a if fwd else b; far=b if fwd else a; p=prob(s0+mf[w_]); T_=M if fwd else M.transpose(2,3); new=torch.empty(E); dist=torch.empty(D,E,5); npm=torch.empty(D,E,r); npv=torch.empty(D,E,r); flt,tgt=(0,1) if fwd else (1,0)
        pn=torch.where(nb>=0,p[nb.clamp(min=0)],torch.tensor(-1.)); tp,ix=pn.topk(min(nz,nb.shape[1]),1); NB=torch.gather(nb,1,ix)
        for i in range(0,E,12000):
            e=torch.arange(i,min(i+12000,E)); nd=node[e]; fr=far[e]; z=NB[nd]; ok=(z>=0); zz=z.clamp(min=0); other=(a if fwd else b)[zz]; ok=ok&(other!=fr[:,None]); w=p[zz]*ok/5; lr=torch.zeros(len(e),z.shape[1]); post=[]
            for d in range(D):
                ob=OB[d][flt][nd]; tg=OB[d][tgt][fr]; av=OB[d][2]                      # [e,5,r] observations of the shared node, targets at the far end
                q=msg[w_][d][zz]                                                       # [e,z,5] trial of the shared node given upstream z
                mz,vz=pm[w_][d][zz],pv[w_][d][zz]                                      # state prediction at the shared trial from upstream
                oz=torch.einsum('ezk,ekr->ezr',q[...,:4],ob[:,:4]); see=q[...,:4].sum(-1,keepdim=True); m1,v1=upd(mz,vz,oz/see.clamp(min=.05),av); m1=mz+see*(m1-mz); v1=vz+see*(v1-vz); m2=phi*m1; v2=phi*phi*v1+(1-phi*phi)*av
                m0=phi*av*(oz); v0=av-phi*phi*av*av*see; ll=lambda mm,vv:-.5*(((tg[:,None]-mm[:,:,None])**2)/(vv+1-av)[:,:,None]+torch.log(vv+1-av)[:,:,None]).sum(-1)
                inc=(ll(m2,v2)-ll(m0,v0))*gain; inc[...,4]=0.; inc=inc.clamp(-6,6).exp()         # [e,z,5] extra evidence on the far trial beyond the direct neighbour
                G=torch.einsum('ezk,ekj->ezj',q,T_[d,e])*inc/5; g=G.sum(2); lr+=torch.log(g.clamp(min=1e-9))-torch.log(pair[d,e])[:,None]; post.append((G/g[...,None].clamp(min=1e-9),m2,v2))
            R=w*lr.clamp(max=40).exp(); r0=(1-w.sum(1)).clamp(min=.02); tot=r0+R.sum(1); new[e]=tot.log().clamp(-cap,3*cap); R=R/tot[:,None]; r0=r0/tot
            for d in range(D):
                Gd,m2,v2=post[d]; base=T_[d,e].mean(1); base=base/base.sum(1,keepdim=True); q=(R[:,:,None]*Gd).sum(1)+r0[:,None]*base; dist[d,e]=q/q.sum(1,keepdim=True)
                k_=T_[d,e].mean(2); k_=k_/k_.sum(1,keepdim=True); av=OB[d][2]; o0=(k_[:,:4,None]*OB[d][flt][node[e]][:,:4]).sum(1); mb=phi*av*o0; vb=av-phi*phi*av*av*k_[:,:4].sum(1,keepdim=True)
                mn=(R[:,:,None]*m2).sum(1)+r0[:,None]*mb; npm[d,e]=mn; npv[d,e]=((R[:,:,None]*(v2+m2*m2)).sum(1)+r0[:,None]*(vb+mb*mb)-mn*mn).clamp(min=1e-4)
        return new,dist,npm,npv
    for it in range(iters):
        out=[sweep(0),sweep(1)]; g=0. if it==0 else damp
        for w_ in(0,1): mf[w_]=g*mf[w_]+(1-g)*out[w_][0]; msg[w_]=g*msg[w_]+(1-g)*out[w_][1]; pm[w_]=out[w_][2]; pv[w_]=out[w_][3]
        if verbose: P=torch.sigmoid(s0+mf[0]+mf[1]+pri); q=prob(s0+mf[0]+mf[1]); print('   BP2',it+1,'links >.5/.9/.99/.999',[(P>t).sum().item() for t in(.5,.9,.99,.999)],'sum p^2 %.0f'%(q*q).sum().item(),f'{time.time()-t0:.0f}s',flush=True)
        if cb is not None and (it%3==2 or it==0): Rr=S.clone(); Rr[a,b]=s0+mf[0]+mf[1]; cb(it+1,Rr)
    Rr=S.clone(); Rr[a,b]=s0+mf[0]+mf[1]; return Rr
