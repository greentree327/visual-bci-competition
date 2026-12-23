"""Learn the carry-over covariance from real consecutive trials. Pair weights w come from the order of the other seven recordings and the 0-40 ms links (no late term), so late activity plays no part in choosing the pairs.
Test: evidence of a recording for the order found in the other seven, with the covariance learned on the other three recordings of that mouse."""
import sys,os; mm=sys.argv[1]; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; NT='l3s1'; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N)
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=.999)
def grp(l): return torch.stack([l[4*a:4*a+4].float().exp().sum(0) for a in range(N)]).view(N,N,4).sum(2)
A={}; Q0={}; U=UN[mm]; ob={}
for k in K:
    c=cum(load(*k)[0]); RHO=.45; A[k]=torch.log(.36+.04*grp(links(c,k[0],NT)))
    if k[0]==mm:
        RHO=0.; Q0[k]=links(c,mm,NT)   # balanced log LR from 0-40 ms only
        e=[]
        for a,z in((0,40),(40,110),(180,250),(40,250)): x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); q=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U)); e.append((q-q.mean(0))/q.std(0))
        B=torch.linalg.solve(e[0].T@e[0]+2000*torch.eye(U),e[0].T@e[3]); y=e[3]-e[0]@B; ob[k]=(e[3],y/y.std(0),(e[1].T@e[2]+e[2].T@e[1])/2/n)
S=sum(A.values()); print('ready',f'{time.time()-t0:.0f}s',flush=True); mk=[k for k in K if k[0]==mm]; P={k:norm(torch.sigmoid(S-A[k]+pri)) for k in mk}; qp=torch.randperm(N,generator=torch.Generator().manual_seed(3)); M={}
for k in mk:
    l=Q0[k]; b=grp(l); i,j=torch.where(l>1.5); w=(P[k][i//4,j//4]*.04*l[i,j].float().exp()/(.36+.04*b[i//4,j//4])).clamp(max=.99); m=w>.05; i,j,w=i[m],j[m],w[m]; f,y,_=ob[k]; M[k]=(f[i].T@(y[j]*w[:,None]),(w*w).sum(),w.sum()); print(k,'pairs',len(w),'sum w %.0f sum w^2 %.0f'%(w.sum(),(w*w).sum()),flush=True)
sh=lambda C:.8*C+.2*torch.diag(torch.diag(C))
def term(k,X,Cx,Cy):
    f,y,_=ob[k]; H=torch.linalg.solve(Cx,X); R=Cy-X.T@H; ev=torch.linalg.eigvalsh(R).min().item()
    if ev<1e-3: return None
    iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); p=f@H; return (p@iR)@y.T-.5*((p@iR)*p).sum(1)[:,None]-.5*((y@iR)*y).sum(1)+.5*((y@iS)*y).sum(1)+.5*(torch.logdet(Cy)-torch.logdet(R))
def ev(k,Z):
    Q=Q0[k].float()+(Z*TS[mm] if Z is not None else 0); r=torch.zeros(n)
    for _ in range(4): kk=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-kk,1)
    Q+=r[:,None]-kk+np.log(n); a=torch.log(.36+.04*grp(Q.clamp(max=12))); a.fill_diagonal_(0); g=lambda a:torch.log(1-P[k]+P[k]*a.exp()).sum(1); return g(a),g(a[qp][:,qp]).sum().item()
res={}
for k in mk:
    o=[x for x in mk if x!=k]; Cx=sh(sum(ob[x][0].T@ob[x][0] for x in o)/(3*n)); Cy=sh(sum(ob[x][1].T@ob[x][1] for x in o)/(3*n)); C=sum(ob[x][2] for x in o)/3; e_,V=torch.linalg.eigh(C); Cp=(V*e_.clamp(min=0))@V.T; Xh=sum(M[x][0] for x in o)/sum(M[x][1] for x in o)
    Lx,Ly=torch.linalg.cholesky(Cx),torch.linalg.cholesky(Cy); wh=lambda X:torch.linalg.solve(Lx,torch.linalg.solve(Ly,X.T).T); un=lambda X:Lx@X@Ly.T; D,D0=wh(Xh),wh(Cp); g=(D*D0).sum()/(D0*D0).sum(); u,s,vt=torch.linalg.svd(D); u0,s0,v0=torch.linalg.svd(D0); se=1/sum(M[x][1] for x in o)**.5
    pr=torch.einsum('ir,ij,rj->r',u0,D,v0); V_={'none':None,'rho .45':.45*Cp,'rho fitted':un(g*D0),'gain per axis':un((u0[:,:24]*pr[:24].clamp(min=0))@v0[:24])}
    for t in(3,6,12): V_[f'learned rank {t}']=un((u[:,:t]*(s[:t]-se*U**.5*.7).clamp(min=0))@vt[:t])
    V_['half learned rank 12 + half assumed']=.5*V_['learned rank 12']+.5*un(g*D0)
    if k==mk[0]: print('fitted rho %.3f'%g,'learned singular values',s[:8].numpy().round(2),'noise edge ~%.2f'%(2*se*U**.5),'assumed shape',s0[:8].numpy().round(2),'learned gain on assumed axes',(pr/s0)[:8].numpy().round(2))
    for nm,X in V_.items():
        Z=None if X is None else term(k,X,Cx,Cy)
        if X is not None and Z is None: res.setdefault(nm,[]).append((torch.zeros(N)*float('nan'),0)); continue
        res.setdefault(nm,[]).append(ev(k,Z))
b=torch.cat([v[0] for v in res['rho .45']])
for nm,v in res.items(): a=torch.cat([x[0] for x in v]); d=a-b; print(mm,f'{nm:36s} evidence {a.sum():8.1f}  vs rho .45 {d.sum():+7.1f} +- {d.std()*len(d)**.5:5.1f}  per recording',[round(x[0].sum().item()) for x in v],'scrambled %.0f'%sum(x[1] for x in v),flush=True)
