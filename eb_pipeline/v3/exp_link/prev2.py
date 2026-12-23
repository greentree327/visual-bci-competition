"""prev.py, cleaned: everything the first 40 ms explain is removed from the response (linear, two windows, fitted on the other sessions); learned map cut to its strongest directions; judged by the evidence of the left-out recording for the order from the other seven, when the term is added to the 0-40 ms links."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; NT='l3s1'; RHO=0.; WY=((40,60),(60,80),(80,110),(110,170)); I=torch.arange(N)
gs=lambda l:l.view(N,4,N,4).sum((1,3))
for m in('mice1','mice2'):
    OL={s:{k:torch.tensor(v) for k,v in np.load(f'ol_{m}_{s}.npz').items()} for s in(1,2,3,4)}; Y={};MR={};E0={}
    for s in OL:
        c=cum(load(m,s)[0]); U=c.shape[1]; f=lambda a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); rs=lambda a,b:(lambda x:(lambda e:(e-e.mean(0))/(e.std(0)+1e-3))(T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U))))(f(a,b))
        E0[s]=torch.cat([rs(0,20),rs(20,40)],1); Y[s]=[rs(a,b) for a,b in WY]; z=np.concatenate([f(40,130).mean(1),f(130,250).mean(1)],1); MR[s]=(z-z.mean(0))/(z.std(0)+1e-3)
    u,sv,vt=torch.linalg.svd(T(sum(MR.values())/4),full_matrices=False); V=vt[:40].T; res={}
    for s in OL:
        tr=[x for x in OL if x!=s]; ft={q:(lambda z:(z-z.mean(0))/z.std(0))(T(sum(MR[x] for x in OL if x!=q)/3)@V) for q in OL}; G=sum(E0[q].T@E0[q] for q in tr); c=cum(load(m,s)[0]); Q0=links(c,m,NT).float(); P=OL[s]['P']
        def ev(Q):
            Q=Q.clone(); Q.view(N,4,N,4)[I,:,I,:]=-40.; r=torch.zeros(n)
            for _ in range(3): kk=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-kk,1)
            a=torch.log(.36+.04*gs((Q+r[:,None]-kk+np.log(n)).clamp(max=12).exp())); a.fill_diagonal_(0); return torch.log(1-P+P*a.exp()).sum(1)
        res.setdefault('0-40 ms links',[]).append(ev(Q0)); ZZ={}
        for wi,(a,b) in enumerate(WY):
            B0=torch.linalg.solve(G+3000*torch.eye(2*U),sum(E0[q].T@Y[q][wi] for q in tr)); r_={q:Y[q][wi]-E0[q]@B0 for q in OL}; S=sum(r_[q].T@r_[q] for q in tr)/(3*n); S=.8*S+.2*torch.diag(torch.diag(S)); L=torch.linalg.cholesky(S); wh={q:torch.linalg.solve_triangular(L,r_[q].T,upper=False).T for q in OL}; C=0;W2=0
            for q in tr: i,j,w=OL[q]['i'],OL[q]['j'],OL[q]['w']; k=w<2; C=C+(ft[q][i//4]*w[:,None]).T@wh[q][j]; W2=W2+(w*w).sum()
            u_,s_,v_=torch.linalg.svd(C/W2); edge=(40**.5+U**.5)*(sum(OL[q]['w'].sum() for q in tr)*.0+W2)**-.5
            if s==1: print(m,f'{a}-{b} ms singular values',s_[:6].numpy().round(3),'pure-noise edge ~%.3f'%edge,flush=True)
            for rk in(1,5):
                Bh=(u_[:,:rk]*s_[:rk])@v_[:rk]; p=ft[s]@Bh; Z=p@wh[s].T; h=.5*(p*p).sum(1)[:,None]
                for sh in(.1,.25):
                    z=(sh*Z-sh*sh*h).repeat_interleave(4,0); ZZ[wi,rk,sh]=z; res.setdefault(f'+ {a}-{b} ms rank {rk} x{sh}',[]).append(ev(Q0+z))
        for rk,sh in((1,.25),(5,.25),(5,.1)): 
            z=sum(ZZ[w_,rk,sh] for w_ in(0,1,2)); res.setdefault(f'+ 40-110 ms all rank {rk} x{sh}',[]).append(ev(Q0+z)); q_=torch.randperm(N,generator=torch.Generator().manual_seed(1)).repeat_interleave(4)*4+torch.arange(4).repeat(N); res.setdefault(f'control: wrong previous character rank {rk} x{sh}',[]).append(ev(Q0+z[q_]))
        del ZZ,Q0
    b_=torch.cat(res['0-40 ms links'])
    for k,v in res.items(): a=torch.cat(v); d=a-b_; print(m,f'{k:52s} evidence {a.sum():7.0f} ({d.sum():+6.0f} +- {d.std()*len(d)**.5:3.0f})',flush=True)
