"""EM for the previous character. trial (character c, day s): residual r = y - day mean of c = g(p) + noise, g(p)=G phi(p), phi = encoder PCs of picture p (2748 training + 340 Task-1 candidates).
Each c has a bag of 5 predecessors shared over days (and mice). Metric: does the bag learned from the OTHER days predict which p explains a day? gain in nats per trial, real vs scrambled characters.
usage: em2.py MODE(early|full) ITERS"""
import sys,numpy as np,torch,time; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
torch.set_num_threads(4); N=2748; mode=sys.argv[1]; IT=int(sys.argv[2]); T=lambda a:torch.tensor(np.asarray(a,np.float32)); rng=np.random.default_rng(0)
CUT=[(0,4),(4,8)] if mode=='early' else [(0,4),(4,8),(8,12),(12,16),(16,20),(20,26),(26,34)]; NF=int(sys.argv[3]) if len(sys.argv)>3 else 50; sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375); D={}
for m in MICE:
    X=raw_train(m); U=MICE[m]; F=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz',allow_pickle=False); f=np.concatenate([F['b5_cnn2_cf'].mean(0).reshape(N,-1),F['b5_cnn2_candT1'].mean(0).reshape(340,-1)]); f=f-f[:N].mean(0); u,sv,vt=np.linalg.svd(f[:N],full_matrices=False); ph=f@vt[:NF].T; ph=ph/ph[:N].std(0)*(sv[:NF]/sv[0])**.5; ph=np.c_[ph,np.ones(len(ph))]
    R=[];Y0=[]
    for s in range(4):
        y=np.concatenate([sq(X[s],a,b) for a,b in CUT],-1); y=y-y.mean((0,1)); r=y-y.mean(1,keepdims=True); R.append(r); l=np.concatenate([sq(X[s],42,46),sq(X[s],46,50)],-1); Y0.append((l-l.mean((0,1))).mean(1))
    R=np.stack(R); S=np.einsum('sniu,sniv->uv',R,R,optimize=True)/(4*N*3); S=.95*S+.05*np.diag(np.diag(S)); L=np.linalg.cholesky(np.linalg.inv(S)); R=R@L
    tw=np.stack([(lambda y:(y-y.mean((0,1))).mean(1))(np.concatenate([sq(X[s],a,b) for a,b in CUT],-1)) for s in range(4)]).mean(0)  # own template
    B_=[]; k=0
    for a,b in CUT: q=np.zeros_like(tw); q[:,k:k+U]=tw[:,k:k+U]; B_.append(q@L); k+=U
    fm=(f[:N]@np.linalg.lstsq(f[:N],tw,rcond=None)[0])@L; B_.append(fm); Bq=np.stack(B_,1); Bq=np.linalg.qr(Bq.transpose(0,2,1))[0]      # own-character subspace per window + smooth prediction
    R=R-np.einsum('snrk,nuk->snru',np.einsum('snru,nuk->snrk',R,Bq,optimize=True),Bq,optimize=True)
    G=np.zeros((ph.shape[1],R.shape[-1])); y0=np.mean(Y0,0); G0=np.linalg.solve(ph[:N].T@ph[:N]+10*np.eye(ph.shape[1]),ph[:N].T@y0); G[:,:2*U]=G0; D[m]=dict(R=T(R.reshape(16*N//4,4,-1)),ph=T(ph),G=T(G@L)); print(m,R.shape,'init |g|^2 %.3f'%((ph@(G@L))**2).sum(1).mean(),flush=True); del X
P=N+340; own=torch.arange(N); H=.8
def LL(d,mu):      # (4N,4,P) log-likelihood ratio of "previous picture is p" vs no information
    b=d['ph']@d['G']; b=b-b.mean(0); return (d['R']-0)@b.T-.5*(b**2).sum(1)
sc=lambda L:torch.log(1-H+H*torch.exp(L.clamp(max=12)).mean(1))      # per day block: evidence that p is in the bag
cz=torch.tensor(rng.permutation(N)); z_=torch.cat([torch.nn.functional.normalize(D[m]['ph'][:N,:-1]-D[m]['ph'][:N,:-1].mean(0),dim=1) for m in MICE],1); K_=z_@z_.T; K_.fill_diagonal_(-9); nn_=K_.argmax(1)
for it in range(IT+1):
    t=time.time(); E={m:sc(LL(D[m],0)).view(4,N,P) for m in MICE}
    tot={m:E[m].sum(0) for m in MICE}
    for m in MICE: E[m]-=0
    pr0=5/P; mk=lambda s:torch.sigmoid(s+np.log(pr0))+.2*pr0
    out=[]; new={}
    for m in MICE:
        o=[m2 for m2 in MICE if m2!=m][0]; d=D[m]; b=d['ph']@d['G']; b=b-b.mean(0); hb=.5*(b**2).sum(1); A=torch.zeros_like(d['G']); Q=torch.zeros(P); res=np.zeros(11)
        for s in range(4):
            dn=tot[m]-E[m][s]; PR={'own':dn,'both':dn+tot[o],'other':tot[o]}
            for i in range(0,N,229):
                ix=torch.arange(i,min(i+229,N)); r=d['R'][s*N+ix]; l=(r@b.T-hb).clamp(max=12); l[torch.arange(len(ix)),:,ix]=-20.
                base=torch.logsumexp(l,2)-np.log(P); 
                for k,(nm,v) in enumerate(PR.items()):
                    for j,q in enumerate((ix,cz[ix],nn_[ix])):
                        w=mk(v[q]); w[torch.arange(len(ix)),ix]=0; w=w/w.sum(1,keepdim=True); res[3*k+j]+=(torch.logsumexp(l+torch.log(w+1e-12)[:,None],2)-base).sum().item()
                    if nm=='both': w=mk(v[ix]); w[torch.arange(len(ix)),ix]=0; q=torch.softmax(l+torch.log(w/w.sum(1,keepdim=True)+1e-12)[:,None],2); m_=q@d['ph']; A+=m_.reshape(-1,m_.shape[-1]).T@r.reshape(-1,r.shape[-1]); Q+=q.sum((0,1)); res[9]+=q.max(2).values.sum().item(); res[10]+=base.sum().item()
        res/=16*N; B=(d['ph']*Q[:,None]).T@d['ph']; new[m]=torch.linalg.solve(B+300*torch.eye(len(B)),A)
        print(it,m,'|g|^2 %.3f'%(2*hb[:N].mean()),'| nats per trial from the bag, real/scrambled/look-alike: own days %.4f %.4f %.4f | +other mouse %.4f %.4f %.4f | other mouse only %.4f %.4f %.4f'%tuple(res[:9]),'| max post %.3f | marg LL %.4f | share Task-1 %.3f'%(res[9],res[10],Q[N:].sum()/Q.sum()),'%.0fs'%(time.time()-t),flush=True)
    for m in MICE: D[m]['G']=new[m]
np.savez(f'em3_{mode}.npz',**{m+'_G':D[m]['G'].numpy() for m in MICE},**{m+'_tot':tot[m].numpy().astype(np.float16) for m in MICE})
