"""Does the clean mean response of the previous character (other sessions) help to predict the first 40 ms of the next trial beyond the single previous trial?
A: weights learned inside trials (cuts at 190/200/210 ms), applied at 250 ms. B: low-rank map learned at the real boundary from probable links of the other recordings. Neutral evidence, on top of network links + previous-character term."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; NT='l3s1'; RHO=0.; I=torch.arange(N); gs=lambda l:l.view(N,4,N,4).sum((1,3)); st=lambda z:(z-z.mean(0))/(z.std(0)+.05); CUT=(190,200,210)
def main(m):
    global PV,CUR
    z=np.load(f'MA_{m}.npz'); w=T(z['w']); iR=T(z['iR']); eh,ey=list(z['eh']),list(z['ey']); S=(1,2,3,4); X={};Y={};M={}
    for s in S:
        c=cum(load(m,s)[0])
        for t in CUT+(250,): X[s,t]=st(T(F(c,t,eh,-1))); M[s,t]=X[s,t].view(N,4,-1).mean(1); Y[s,t]=st(T(F(c,t if t<250 else 0,ey,1)))
    OL={s:{k:torch.tensor(v) for k,v in np.load(f'ol_{m}_{s}.npz').items()} for s in S}; res={}
    for s in S:
        tr=[x for x in S if x!=s]; mn=lambda q,t:sum(M[x,t] for x in S if x!=q and (x!=s or q==s))/len([x for x in S if x!=q and (x!=s or q==s)])
        _,_,vt=torch.linalg.svd(sum(mn(q,200)-mn(q,200).mean(0) for q in tr),full_matrices=False); V=vt[:150].T; mf={(q,t):(lambda a:a-a.mean(0))(mn(q,t)@V) for q in S for t in CUT+(250,)}
        px=X[s,250].shape[1]; A=0;b=0
        for q in tr:
            for t in CUT: Zx=torch.cat([X[q,t],mf[q,t].repeat_interleave(4,0)],1); A=A+Zx.T@Zx; b=b+Zx.T@Y[q,t]
        nr=len(tr)*len(CUT)*n; W=torch.linalg.solve(A+.03*nr*torch.eye(len(A)),b); W0=torch.linalg.solve(A[:px,:px]+.03*nr*torch.eye(px),b[:px]); e=0;e0=0
        for t in CUT: y=Y[s,t]; e+=((y-torch.cat([X[s,t],mf[s,t].repeat_interleave(4,0)],1)@W)**2).mean().item()/3; e0+=((y-X[s,t]@W0)**2).mean().item()/3
        print(m,s,'held-out session, inside trials: unexplained variance trial only %.4f, with character mean %.4f'%(e0,e),flush=True)
        p=X[s,250]@w; B=Y[s,250]; dA=X[s,250]@(W[:px]-W0)+(mf[s,250]@W[px:]).repeat_interleave(4,0)
        C=0;w2=0;L=torch.linalg.cholesky(iR)                                         # residuals whitened: r@L
        for q in tr: i,j,ww=(OL[q][k] for k in'ijw'); f=mf[q,250][:,:40]; f=f/f.std(0); r=(Y[q,250][j]-X[q,250][i]@w)@L; r=r-(ww[:,None]*r).sum(0)/ww.sum(); C=C+(f[i//4]*ww[:,None]).T@r; w2=w2+(ww*ww).sum()
        u,sv,v=torch.linalg.svd(C/w2,full_matrices=False); f=mf[s,250][:,:40]; f=f/f.std(0); print('   boundary map singular values',sv[:5].numpy().round(2),flush=True)
        c=cum(load(m,s)[0]); PV=.1; CUR=(m,s); Q0=links(c,m,NT).float(); CUR=None; PV=0.; P=OL[s]['P']; pm=torch.randperm(N,generator=torch.Generator().manual_seed(1))
        def ev(Q):
            Q=Q.clone(); Q.view(N,4,N,4)[I,:,I,:]=-40.; r=torch.zeros(n)
            for _ in range(3): kk=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-kk,1)
            a=torch.log(.36+.04*gs((Q+r[:,None]-kk+np.log(n)).clamp(max=12).exp())); a.fill_diagonal_(0); return torch.log(1-P+P*a.exp()).sum(1)
        def zz(d): g=d@iR; return g@B.T-(g*p).sum(1)[:,None]-.5*(g*d).sum(1)[:,None]
        res.setdefault('links + previous-character term',[]).append(ev(Q0)); rowp=(4*pm[:,None]+torch.arange(4)).flatten()
        for sh in(.3,.6,1.): res.setdefault(f'+ A inside-trial x{sh}',[]).append(ev(Q0+zz(sh*dA)))
        res.setdefault('   control A wrong character',[]).append(ev(Q0+zz(.6*(X[s,250]@(W[:px]-W0)+(mf[s,250][pm]@W[px:]).repeat_interleave(4,0)))))
        Li=torch.linalg.inv(L)
        for rk in(2,5,10):
            dB=(f@((u[:,:rk]*sv[:rk])@v[:rk])@Li).repeat_interleave(4,0)
            for sh in(.05,.1,.2): res.setdefault(f'+ B boundary rank {rk} x{sh}',[]).append(ev(Q0+zz(sh*dB)))
            if rk==5: res.setdefault('   control B wrong character x.1',[]).append(ev(Q0+zz(.1*dB[rowp])))
        print('  ',s,f'{time.time()-t0:.0f}s',flush=True)
    b=torch.cat(res['links + previous-character term'])
    for k,v in res.items(): a=torch.cat(v); d=a-b; print(m,f'{k:36s} evidence {a.sum():7.0f} ({d.sum():+6.0f} +- {d.std()*len(d)**.5:3.0f})',flush=True)
for m in('mice1','mice2'): main(m)
