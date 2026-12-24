"""Where does the residual information sit? Across-session products of residual gradients per block and per rank of the noise principal components."""
import sys; exec(open('gr.py').read().split("\nif __name__")[0]); m=sys.argv[1]; SSl=[int(x) for x in sys.argv[2].split(',')]; U=UN[m]; NX=['r0-40','r40-130','r130-215','r215-250','m40-130','m130-215','m215-250']; NY=['r0-40','r40-80','r80-150','r150-250','raw0-18','raw18-40']; M={}; Cx=0; Cy=0; Z={}
for s in SSl: o=S(m,s); q=R(o); C,n=grad(o,q,o.x,o.y); M[s]=C/n; Cx=Cx+o.x.T@o.x/len(o.x); Cy=Cy+o.y.T@o.y/len(o.y); P(s,'present %.3f'%ll(q,None,None)); del o,q
Cx/=len(SSl); Cy/=len(SSl); pr=lambda T_:np.mean([(T_[a]*T_[b]).sum() for a in SSl for b in SSl if b<a]); nx,ny=len(NX),len(NY); W={}
def basis(C,k,nw,shared=True):   # per window: whitened top PCs
    B=[]
    for w in range(nw): c=C[w*U:w*U+U,w*U:w*U+U]; e,V=np.linalg.eigh(c); B.append((V/np.sqrt(e.clip(1e-3)))[:,::-1][:,:k])
    return B
for k in (5,10,20,40,80,U):
    a,b=basis(Cx,k,nx),basis(Cy,k,ny); T_={s:np.block([[a[i].T@M[s][i*U:i*U+U,j*U:j*U+U]@b[j] for j in range(ny)] for i in range(nx)]) for s in SSl}; tot=pr(T_); null=[(T_[s]**2).sum() for s in SSl]
    print('top',k,'PCs per window: sum over blocks (not independent) %.3f, noise norm %.2f'%(tot,np.mean(null)),flush=True)
    if k in(20,U):
        for i in range(nx): print('   %9s'%NX[i],' '.join('%7.3f'%pr({s:T_[s][i*k:i*k+k,j*k:j*k+k] for s in SSl}) for j in range(ny)))
print('columns',NY)
print('same-unit only (z-scored units):'); 
for i in range(nx): print('   %9s'%NX[i],' '.join('%7.3f'%pr({s:np.diag(M[s][i*U:i*U+U,j*U:j*U+U]) for s in SSl}) for j in range(ny)),'  all units',' '.join('%7.3f'%pr({s:M[s][i*U:i*U+U,j*U:j*U+U] for s in SSl}) for j in range(ny)))
