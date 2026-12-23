"""Learn the carry-over covariance from real consecutive trials. Pair weights w come from the order of the other seven recordings and the 0-40 ms links (no late term), so late activity plays no part in choosing the pairs.
Test: evidence of a recording for the order found in the other seven, with the covariance learned on the other three recordings of that mouse."""
import sys,os; mm=sys.argv[1]; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; NT='l3s1'; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N)
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=.999)
def grp(l): return torch.stack([l[4*a:4*a+4].float().exp().sum(0) for a in range(N)]).view(N,N,4).sum(2)
A={}; Q0={}; WX={}; U=UN[mm]; ob={}
for k in K:
    c=cum(load(*k)[0]); RHO=.45; A[k]=torch.log(.36+.04*grp(links(c,k[0],NT)))
    if k[0]==mm:
        RHO=0.; Q0[k]=links(c,mm,NT)   # balanced log LR from 0-40 ms only
        e=[]
        for a,z in((0,40),(40,110),(180,250),(40,250),(130,250),(40,130),(40,180),(0,250)): x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); q=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U)); e.append((q-q.mean(0))/q.std(0))
        B=torch.linalg.solve(e[0].T@e[0]+2000*torch.eye(U),e[0].T@e[3]); y=e[3]-e[0]@B; WX[k]=e; ob[k]=(e[3],y/y.std(0),(e[1].T@e[2]+e[2].T@e[1])/2/n)
S=sum(A.values()); print('ready',f'{time.time()-t0:.0f}s',flush=True); mk=[k for k in K if k[0]==mm]; P={k:norm(torch.sigmoid(S-A[k]+pri)) for k in mk}; qp=torch.randperm(N,generator=torch.Generator().manual_seed(3)); M={}; PI={}
for k in mk:
    l=Q0[k]; b=grp(l); l.view(N,4,N,4)[torch.arange(N),:,torch.arange(N),:]=-9.; i,j=torch.where(l>1.5); w=(P[k][i//4,j//4]*.04*l[i,j].float().exp()/(.36+.04*b[i//4,j//4])).clamp(max=.99); m=w>.05; i,j,w=i[m],j[m],w[m]; PI[k]=(i,j,w); f,y,_=ob[k]; M[k]=(f[i].T@(y[j]*w[:,None]),(w*w).sum(),w.sum()); print(k,'pairs',len(w),'sum w %.0f sum w^2 %.0f'%(w.sum(),(w*w).sum()),flush=True)
sh=lambda C:.8*C+.2*torch.diag(torch.diag(C))
def term(k,X,Cx,Cy):
    f,y,_=ob[k]; H=torch.linalg.solve(Cx,X); R=Cy-X.T@H; ev=torch.linalg.eigvalsh(R).min().item()
    if ev<1e-3: return None
    iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); p=f@H; return (p@iR)@y.T-.5*((p@iR)*p).sum(1)[:,None]-.5*((y@iR)*y).sum(1)+.5*((y@iS)*y).sum(1)+.5*(torch.logdet(Cy)-torch.logdet(R))
def ev(k,Z):
    Q=Q0[k].float()+(Z*TS[mm] if Z is not None else 0); r=torch.zeros(n)
    Q[torch.arange(n),torch.arange(n)]=-40.; Q.view(N,4,N,4)[torch.arange(N),:,torch.arange(N),:]=-40.
    for _ in range(4): kk=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-kk,1)
    Q+=r[:,None]-kk+np.log(n); a=torch.log(.36+.04*grp(Q.clamp(max=12))); a.fill_diagonal_(0); g=lambda a:torch.log(1-P[k]+P[k]*a.exp()).sum(1); return g(a),g(a[qp][:,qp]).sum().item()
res={}
def fit(o,fx,fy,X0):   # generic: x features, y features, cross-covariance
    Cx=sh(sum(fx(x).T@fx(x) for x in o)/(len(o)*n)); Cy=sh(sum(fy(x).T@fy(x) for x in o)/(len(o)*n)); H=torch.linalg.solve(Cx,X0); R=Cy-X0.T@H; m=torch.linalg.eigvalsh(R).min().item()
    if m<1e-3: return None
    iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy); ld=.5*(torch.logdet(Cy)-torch.logdet(R))
    def z(k): f,y=fx(k),fy(k); p=f@H; return (p@iR)@y.T-.5*((p@iR)*p).sum(1)[:,None]-.5*((y@iR)*y).sum(1)+.5*((y@iS)*y).sum(1)+ld
    return z
psd=lambda C:(lambda e,V:(V*e.clamp(min=0))@V.T)(*torch.linalg.eigh(C))
for k in mk:
    o=[x for x in mk if x!=k]; Cp=psd(sum(ob[x][2] for x in o)/3); B=torch.linalg.solve(sum(WX[x][0].T@WX[x][0] for x in o)+6000*torch.eye(U),sum(WX[x][0].T@WX[x][3] for x in o)); f3=lambda x:WX[x][3]; y3=lambda x:ob[x][1]; Wo={x:M[x] for x in o}; g=.6
    Mx=lambda fx,fy:sum(fx(x)[PI[x][0]].T@(fy(x)[PI[x][1]]*PI[x][2][:,None]) for x in o)/sum(Wo[x][1] for x in o)
    out={'base .6':fit(o,f3,y3,g*Cp),'x 130-250':fit(o,lambda x:WX[x][4],y3,g*Cp),'x 0-250':fit(o,lambda x:WX[x][7],y3,g*Cp),'y 40-130':fit(o,f3,lambda x:WX[x][5],g*Cp),'y 40-180':fit(o,f3,lambda x:WX[x][6],g*Cp),'y 40-250 raw':fit(o,f3,f3,g*Cp)}
    Xl=Mx(f3,y3)
    for a in(.1,.2,.35): out[f'{1-a:.2f} assumed + {a} learned']=fit(o,f3,y3,(1-a)*g*Cp+a*.6*Xl)
    XL=lambda x:torch.clamp(f3(x),-3,3); out['clipped 3 sd']=fit(o,XL,lambda x:y3(x).clamp(-3,3),g*Cp*.9)
    for nm,z in out.items(): res.setdefault(nm,[]).append((torch.zeros(N)*float('nan'),0) if z is None else ev(k,z(k)))
    zz=out['base .6'](k)
    for s_ in(.7,.85,1.2): res.setdefault(f'base .6 x {s_}',[]).append(ev(k,zz*s_))
b=torch.cat([v[0] for v in res['base .6']])
for nm,v in res.items(): a=torch.cat([x[0] for x in v]); d=a-b; print(mm,f'{nm:30s} evidence {a.sum():8.1f}  vs base {d.sum():+7.1f} +- {d.std()*len(d)**.5:5.1f}','scrambled %.0f'%sum(x[1] for x in v),flush=True)
