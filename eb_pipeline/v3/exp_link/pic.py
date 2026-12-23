"""Previous-character effect predicted from the PICTURE of the previous character instead of (or with) its mean response. Maps fitted on three recordings' probable links, tested on the fourth (neutral evidence on top of the 0-40 ms links)."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; NT='l3s1'; RHO=0.; PV=0.; I=torch.arange(N); gs=lambda l:l.view(N,4,N,4).sum((1,3)); st=lambda z:(z-z.mean(0))/(z.std(0)+1e-3)
import fitb; G=torch.tensor((np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32)); assert len(G)==N
g8=torch.nn.functional.avg_pool2d(G[:,None],8).flatten(1); g4=torch.nn.functional.avg_pool2d(G[:,None],4).flatten(1); pc=lambda x,k:(lambda c:st(c@torch.linalg.svd(c,full_matrices=False)[2][:k].T))(x-x.mean(0)); X8=pc(g8,40); X4=pc(g4,100); ink=st(G.flatten(1).sum(1,keepdim=True))
def main():
    for m in('mice1','mice2'):
        OL={s:{k:torch.tensor(v) for k,v in np.load(f'ol_{m}_{s}.npz').items()} for s in(1,2,3,4)}; D={s:fitb.parts(cum(load(m,s)[0])) for s in OL}; res={}
        for s in OL:
            tr=[x for x in OL if x!=s]; Q0=links(cum(load(m,s)[0]),m,NT).float(); P=OL[s]['P']; GG=sum(D[q][0].T@D[q][0] for q in tr); U=D[s][1][0].shape[1]; perm=torch.randperm(N,generator=torch.Generator().manual_seed(1))
            def ev(Q):
                Q=Q.clone(); Q.view(N,4,N,4)[I,:,I,:]=-40.; r=torch.zeros(n)
                for _ in range(3): kk=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-kk,1)
                a=torch.log(.36+.04*gs((Q+r[:,None]-kk+np.log(n)).clamp(max=12).exp())); a.fill_diagonal_(0); return torch.log(1-P+P*a.exp()).sum(1)
            _,_,vt=torch.linalg.svd(sum(D[x][2] for x in tr)/3,full_matrices=False); V=vt[:40].T; nf={q:st(sum(D[x][2] for x in OL if x!=q and (x!=s or q==s))@V) for q in OL}
            F={'response':nf,'ink only':{q:ink for q in OL},'picture 40':{q:X8 for q in OL},'picture 100':{q:X4 for q in OL}}; T_={}
            res.setdefault('0-40 ms only',[]).append(ev(Q0))
            for name,f in F.items():
                W=[]
                for wi in range(len(fitb.WY)):
                    B0=torch.linalg.solve(GG+3000*torch.eye(2*U),sum(D[q][0].T@D[q][1][wi] for q in tr)); r={q:D[q][1][wi]-D[q][0]@B0 for q in OL}; S=sum(r[q].T@r[q] for q in tr)/(3*n); L=torch.linalg.cholesky(.8*S+.2*torch.diag(torch.diag(S))); C=0;w2=0
                    for q in tr: i,j,w=(OL[q][k] for k in'ijw'); C=C+(f[q][i//4]*w[:,None]).T@torch.linalg.solve_triangular(L,r[q].T,upper=False).T[j]; w2=w2+(w*w).sum()
                    W.append((torch.linalg.svd(C/w2,full_matrices=False),torch.linalg.solve_triangular(L,r[s].T,upper=False).T))
                if s==1: print(m,name,'singular values',[x[0][1][:4].numpy().round(2).tolist() for x in W],flush=True)
                for rk in((1,) if name=='ink only' else (3,5,10)):
                    a=0;h=0
                    for (u,sv,v),y in W: p=f[s]@((u[:,:rk]*sv[:rk])@v[:rk]); a=a+p@y.T; h=h+.5*(p*p).sum(1)[:,None]
                    T_[name,rk]=(a,h)
                    for sh in(.1,.2):
                        z=sh*a-sh*sh*h; res.setdefault(f'+ {name} rank {rk} x{sh}',[]).append(ev(Q0+z.repeat_interleave(4,0)))
                        if rk==5 and sh==.1: res.setdefault(f'   control {name} wrong previous',[]).append(ev(Q0+z[perm].repeat_interleave(4,0)))
            for p in('picture 40','picture 100'):
                for sh in(.06,.1): z=sum(sh*T_[k,5][0]-sh*sh*T_[k,5][1] for k in('response',p)); res.setdefault(f'+ response and {p} rank 5 x{sh}',[]).append(ev(Q0+z.repeat_interleave(4,0)))
            print(m,s,f'{time.time()-t0:.0f}s',flush=True)
        b=torch.cat(res['0-40 ms only'])
        for k,v in res.items(): a=torch.cat(v); d=a-b; print(m,f'{k:44s} evidence {a.sum():7.0f} ({d.sum():+6.0f} +- {d.std()*len(d)**.5:3.0f})',flush=True)
main()
