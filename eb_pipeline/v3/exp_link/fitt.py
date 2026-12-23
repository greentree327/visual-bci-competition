"""Maps for the tail term (see tail.py): MA-style linear parts A (inside trials) and B (real boundary, probable links, rank 5). Writes TL_{mouse}_{sessions}.pt for sessions 123 (held-out tests on session 4) and 1234 (real)."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); N=2748; n=4*N; st=lambda z:(z-z.mean(0))/(z.std(0)+.05); CUT=(190,200,210)
def main(m):
    z=np.load(f'MA_{m}.npz'); w=T(z['w']); iR=T(z['iR']); eh,ey=list(z['eh']),list(z['ey']); X={};Y={};M={}; L=torch.linalg.cholesky(iR); Li=torch.linalg.inv(L)
    for s in(1,2,3,4):
        c=cum(load(m,s)[0])
        for t in CUT+(250,): X[s,t]=st(T(F(c,t,eh,-1))); M[s,t]=X[s,t].view(N,4,-1).mean(1); Y[s,t]=st(T(F(c,t if t<250 else 0,ey,1)))
    for tr in((1,2,3),(1,2,3,4)):
        mn=lambda q,t:(lambda a:a-a.mean(0))(sum(M[x,t] for x in tr if x!=q)/(len(tr)-1)); _,_,vt=torch.linalg.svd(sum(mn(q,200) for q in tr),full_matrices=False); V=vt[:150].T; px=X[1,250].shape[1]; A=0;b=0
        for q in tr:
            for t in CUT: Zx=torch.cat([X[q,t],(mn(q,t)@V).repeat_interleave(4,0)],1); A=A+Zx.T@Zx; b=b+Zx.T@Y[q,t]
        nr=len(tr)*len(CUT)*n; W=torch.linalg.solve(A+.03*nr*torch.eye(len(A)),b); W0=torch.linalg.solve(A[:px,:px]+.03*nr*torch.eye(px),b[:px]); C=0;w2=0
        for q in tr:
            o=np.load(f'ol_{m}_{q}.npz'); i,j,ww=(torch.tensor(o[k]) for k in'ijw'); f=mn(q,250)@V[:,:40]; f=f/f.std(0); r=(Y[q,250][j]-X[q,250][i]@w)@L; r=r-(ww[:,None]*r).sum(0)/ww.sum(); C=C+(f[i//4]*ww[:,None]).T@r; w2=w2+(ww*ww).sum()
        u,sv,v=torch.linalg.svd(C/w2,full_matrices=False); torch.save(dict(V=V,dX=W[:px]-W0,dM=W[px:],Bm=(u[:,:5]*sv[:5])@v[:5]@Li,w=w,iR=iR),f"TL_{m}_{''.join(map(str,tr))}.pt"); print(m,tr,'saved',flush=True)
for m in('mice1','mice2'): main(m)
