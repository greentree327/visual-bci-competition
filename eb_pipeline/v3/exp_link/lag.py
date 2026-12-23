# how long does the carried-over state last? trial-level link posteriors W (order from the other seven recordings); chains W, W^2, W^3, W^4. Control: same procedure with the characters of the order permuted (links of equal strength, wrong order).
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; NT='l3s1'; RHO=0.45; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N)
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=1)
A={};Lk={}
for k in K:
    l=links(cum(load(*k)[0]),k[0],NT); M=torch.stack([l[4*a:4*a+4].float().exp().sum(0) for a in range(N)]); b=M.view(N,N,4).sum(2); A[k]=torch.log(.36+.04*b); i,j=torch.where(l>2.5); Lk[k]=(i,j,l[i,j].float(),b[i//4,j//4]); del l,M,b
S=sum(A.values()); acc={}
for k in K:
    i,j,L,b=Lk[k]; U=UN[k[0]]; c=cum(load(*k)[0]); E=[]
    for a,z in((40,250),(0,40)): x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(4*N,U)); E.append((e-e.mean(0))/e.std(0))
    f=E[0]; iC=torch.linalg.inv(.8*(f.T@f/len(f))+.2*torch.eye(U)); fi=f@iC; pr=f.mean(1); pr=(pr-pr.mean())/pr.std()
    for lab in('real','control'):
        SS=S-A[k]
        if lab=='control': q=torch.randperm(N,generator=torch.Generator().manual_seed(7)); SS=SS[q][:,q]
        p=norm(torch.sigmoid(SS+pri)); w=(p[i//4,j//4]*.04*L.exp()/(.36+.04*b)).clamp(max=.98); m=w>.1; W=torch.sparse_coo_tensor(torch.stack([i[m],j[m]]),w[m],(4*N,4*N)).coalesce(); V=W
        for lag in(1,2,3,4,6):
            while acc.get('l',1)<lag: V=torch.sparse.mm(V,W).coalesce(); acc['l']=acc.get('l',1)+1
            I,v=V.indices(),V.values(); u=(v>.02)&(I[0]//4!=I[1]//4); I=I[:,u]; v=v[u]; s=(fi[I[0]]*f[I[1]]).sum(1); r=pr[I[0]]*pr[I[1]]; acc.setdefault((k[0],lab,lag),[]).append((v,s.clamp(-60,60),r.clamp(-6,6)))
        acc['l']=1
for mm in('mice1','mice2'):
    for lag in(1,2,3,4,6):
        o=''
        for lab in('real','control'):
            v,s,r=(torch.cat([z[q] for z in acc[mm,lab,lag]]) for q in range(3)); n=v.sum(); o+=f' | {lab}: {len(v)} pairs, weight {n:.0f}, similarity {(v*s).sum()/n:+.3f} +- {((v*(s-(v*s).sum()/n))**2).sum()**.5/n:.3f}, rate corr {(v*r).sum()/n:+.3f}'
        print(mm,'lag',lag,o,flush=True)
