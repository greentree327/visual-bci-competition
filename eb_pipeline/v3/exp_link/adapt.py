"""Adaptation: residual of neuron u after character b, preceded by a:  r = Ma_u (beta_u + alpha_u Mb_u) + noise, Ma/Mb = mean responses of a and b from the other sessions (two windows for Ma). Few parameters per neuron.
Fitted on real links (chosen by 0-40 ms only) of three recordings, tested on the fourth with the neutral evidence, on top of 0-40 ms links + previous-character map."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; NT='l3s1'; RHO=0.; PV=0.; WY=((40,60),(60,80),(80,110),(110,170),(170,250)); I=torch.arange(N); gs=lambda l:l.view(N,4,N,4).sum((1,3)); st=lambda z:(z-z.mean(0))/(z.std(0)+1e-3)
for m in('mice1','mice2'):
    OL={s:{k:torch.tensor(v) for k,v in np.load(f'ol_{m}_{s}.npz').items()} for s in(1,2,3,4)}; Y={};E0={};MA={};MB={}
    for s in OL:
        c=cum(load(m,s)[0]); U=c.shape[1]; f=lambda a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); rs=lambda a,b:(lambda x:st(T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U))))(f(a,b)); E0[s]=torch.cat([rs(0,20),rs(20,40)],1); Y[s]=[rs(a,b) for a,b in WY]; MA[s]=[T(f(40,130).mean(1)),T(f(130,250).mean(1))]; MB[s]=[T(f(a,b).mean(1)) for a,b in WY]
    oth=lambda D,q,w:st(sum(D[x][w] for x in OL if x!=q)/3); res={}
    for s in OL:
        tr=[x for x in OL if x!=s]; G=sum(E0[q].T@E0[q] for q in tr); c=cum(load(m,s)[0]); PV=0.; Q0=links(c,m,NT).float(); PV=.1; CUR=(m,s); Q1=Q0+prevterm(c,m)*TS[m]/.8; CUR=None; P=OL[s]['P']
        def ev(Q):
            Q=Q.clone(); Q.view(N,4,N,4)[I,:,I,:]=-40.; r=torch.zeros(n)
            for _ in range(3): kk=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-kk,1)
            a=torch.log(.36+.04*gs((Q+r[:,None]-kk+np.log(n)).clamp(max=12).exp())); a.fill_diagonal_(0); return torch.log(1-P+P*a.exp()).sum(1)
        res.setdefault('0-40 + previous-character map',[]).append(ev(Q1)); q_=torch.randperm(N,generator=torch.Generator().manual_seed(1)); Zt={}
        for wi in range(len(WY)):
            B0=torch.linalg.solve(G+3000*torch.eye(2*U),sum(E0[q].T@Y[q][wi] for q in tr)); r_={q:Y[q][wi]-E0[q]@B0 for q in OL}; sd=sum((r_[q]**2).mean(0) for q in tr)/3; A=0;b=0;W2=0
            for q in tr:
                i,j,w=OL[q]['i'],OL[q]['j'],OL[q]['w']; a1,a2,mb=oth(MA,q,0)[i//4],oth(MA,q,1)[i//4],oth(MB,q,wi)[j//4]; X=torch.stack([a1,a2,a1*mb,a2*mb],-1); b=b+torch.einsum('e,eu,euk->uk',w,r_[q][j],X); W2=W2+(w*w).sum(); A=A+torch.einsum('e,euk,eul->ukl',w,X,X)/w.sum()/3
            C=torch.linalg.solve(A+.1*torch.eye(4),(b/W2)[...,None])[...,0]                                        # U x 4
            a1,a2,mb=oth(MA,s,0),oth(MA,s,1),oth(MB,s,wi).repeat_interleave(4,0); y=r_[s][:, :]
            for kind,D in(('main only',C*torch.tensor([1.,1,0,0])),('pair only',C*torch.tensor([0,0,1.,1]))):
                g1,g2=D[:,0]+D[:,2]*mb,D[:,1]+D[:,3]*mb; L=a1@((g1*y/sd).T)+a2@((g2*y/sd).T); H=.5*((a1*a1)@((g1*g1/sd).T)+2*(a1*a2)@((g1*g2/sd).T)+(a2*a2)@((g2*g2/sd).T)); Zt[kind,wi]=(L,H)
            if s==1: print(m,WY[wi],'median |coef| x10',(C.abs().median(0)[0]*10).numpy().round(2),'mean',(C.mean(0)*10).numpy().round(2),flush=True)
        for kind in('main only','pair only'):
            for ws,lab in((range(1),'40-60'),(range(1,2),'60-80'),(range(2,3),'80-110'),(range(3,4),'110-170'),(range(4,5),'170-250'),(range(5),'all')):
                L=sum(Zt[kind,w][0] for w in ws); H=sum(Zt[kind,w][1] for w in ws)
                for sh in((.03,.08) if lab!='all' else (.03,.08,.15)):
                    if lab!='all' and sh==.03: continue
                    z=(sh*L-sh*sh*H).repeat_interleave(4,0); res.setdefault(f'+ {kind} {lab} x{sh}',[]).append(ev(Q1+z))
                    if lab=='all' and sh==.08: res.setdefault(f'   control, wrong previous: {kind}',[]).append(ev(Q1+(sh*L-sh*sh*H)[q_].repeat_interleave(4,0)))
        print(m,s,f'{time.time()-t0:.0f}s',flush=True)
    b_=torch.cat(res['0-40 + previous-character map'])
    for k,v in res.items(): a=torch.cat(v); d=a-b_; print(m,f'{k:44s} evidence {a.sum():7.0f} ({d.sum():+6.0f} +- {d.std()*len(d)**.5:3.0f})',flush=True)
