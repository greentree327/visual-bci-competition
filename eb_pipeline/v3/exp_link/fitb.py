"""Fit the previous-character map. usage: fitb.py ; writes PB_{mouse}_{sessions}.pt for sessions 123 (held-out tests on session 4) and 1234 (real)."""
import numpy as np,torch; from data import *; torch.set_num_threads(4); N=2748; n=4*N; T=lambda q:torch.tensor(np.asarray(q,np.float32)); WY=((40,60),(60,80),(80,110)); RK=5
def parts(c):
    c=c[:n]; U=c.shape[1]; f=lambda a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); rs=lambda a,b:(lambda x:(lambda e:(e-e.mean(0))/(e.std(0)+1e-3))(T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U))))(f(a,b)); z=np.concatenate([f(40,130).mean(1),f(130,250).mean(1)],1)
    return torch.cat([rs(0,20),rs(20,40)],1),[rs(a,b) for a,b in WY],T((z-z.mean(0))/(z.std(0)+1e-3))
if __name__=='__main__':
    for m in('mice1','mice2'):
        D={s:parts(cum(load(m,s)[0])) for s in(1,2,3,4)}; OL={s:{k:torch.tensor(np.load(f'ol_{m}_{s}.npz')[k]) for k in'ijw'} for s in D}
        for tr in((1,2,3),(1,2,3,4)):
            _,_,vt=torch.linalg.svd(sum(D[s][2] for s in tr)/len(tr),full_matrices=False); V=vt[:40].T; o={'V':V,'win':[]}; ft={q:(lambda z:(z-z.mean(0))/z.std(0))(sum(D[x][2] for x in tr if x!=q)@V) for q in tr}; G=sum(D[q][0].T@D[q][0] for q in tr); U=D[1][1][0].shape[1]
            for wi in range(len(WY)):
                B0=torch.linalg.solve(G+3000*torch.eye(2*U),sum(D[q][0].T@D[q][1][wi] for q in tr)); r={q:D[q][1][wi]-D[q][0]@B0 for q in tr}; S=sum(r[q].T@r[q] for q in tr)/(len(tr)*n); L=torch.linalg.cholesky(.8*S+.2*torch.diag(torch.diag(S))); C=0;W=0
                for q in tr: i,j,w=(OL[q][x] for x in'ijw'); C=C+(ft[q][i//4]*w[:,None]).T@torch.linalg.solve_triangular(L,r[q].T,upper=False).T[j]; W=W+(w*w).sum()
                u,s,v=torch.linalg.svd(C/W); o['win'].append((B0,L,(u[:,:RK]*s[:RK])@v[:RK]))
            torch.save(o,f"PB_{m}_{''.join(map(str,tr))}.pt"); print(m,tr,'saved')
