"""Unbiased (across-session product) information in the cross-covariance of real pairs, per window pair; weights exclude the pair's own link."""
import sys,com; from feat import *; m=sys.argv[1]; SS=[int(x) for x in sys.argv[2].split(',')]; U=UN[m]
def links(m,s): f=f'/dev/shm/i_full{m}_{m}_4.npy' if s==4 else f'/dev/shm/b_full_{m}_{s}.npy'; return np.load(f,mmap_mode='r')
def wh(x,lam=.3):   # whiten within window, shrunk
    x=x-x.mean(0); C=x.T@x/len(x); C=(1-lam)*C+lam*np.eye(len(C))*np.trace(C)/len(C); e,V=np.linalg.eigh(C); return x@(V/np.sqrt(e))@V.T
if __name__=='__main__':
    R={}
    for s in SS:
        O=order(f'ord_{m}_{s}.npz'); blk=blocks(links(m,s),O[1],O[2]); rounds(O,blk,clk(m,s)); w0=com.W0; n,i,j=np.nonzero(w0>.05); wt=w0[n,i,j]; I=4*O[1][n]+i; J=4*O[2][n]+j; f=feats(m,s); print(s,'pairs',len(wt),'sum w %.0f sum w2 %.0f'%(wt.sum(),(wt**2).sum()),flush=True); g=np.random.default_rng(0); rr=O[0][n]; pj=np.arange(len(J)); [pj.__setitem__(np.nonzero(rr==q)[0],g.permutation(np.nonzero(rr==q)[0])) for q in range(5)]
        for kx in('xr','xm'):
            for ky in('yr','yraw'):
                for wi in range(7 if kx=='xr' else 7):
                    X=wh(f[kx][:,wi]); X=X.repeat(4,0) if kx=='xm' else X; X=X[I]*wt[:,None]
                    for wj in range(f[ky].shape[1]):
                        if (ky,wj) not in R.setdefault(('Y',s),{}): R['Y',s][ky,wj]=wh(f[ky][:,wj])
                        Y=R['Y',s][ky,wj]; R[s,kx,ky,wi,wj]=(X.T@Y[J]/(wt**2).sum(),X.T@Y[J[pj]]/(wt**2).sum())
        del R['Y',s]
    import itertools as it
    for kx in('xr','xm'):
        for ky,nj in(('yr',8),('yraw',4)):
            print(kx,'->',ky,'rows history window, columns response window: nats per link = sum(C_s C_t)/2 averaged over session pairs; last line null sd'); nl=[]
            for wi in range(7): 
                v=[]; 
                for wj in range(nj): v.append(np.mean([(R[s,kx,ky,wi,wj][0]*R[t,kx,ky,wi,wj][0]).sum()/2 for s,t in it.combinations(SS,2)])); nl.append(np.mean([(R[s,kx,ky,wi,wj][1]*R[t,kx,ky,wi,wj][1]).sum()/2 for s,t in it.combinations(SS,2)]))
                v0=[np.mean([(R[s,kx,ky,wi,wj][1]*R[t,kx,ky,wi,wj][1]).sum()/2 for s,t in it.combinations(SS,2)]) for wj in range(nj)]; print('  '+' '.join('%7.3f'%x for x in v),'  | same round, other trial ',' '.join('%6.3f'%x for x in v0))
            print('  null mean %.4f sd %.4f'%(np.mean(nl),np.std(nl)),flush=True)
