"""Identity of grouped test trials given the order. Exact sum over the trial->round assignments of a group for every candidate character; neighbours through the current identity posterior; trial-round posteriors of the session refined with the same order."""
import numpy as np, itertools, numba as nb
N=2748; PM=np.array(list(itertools.permutations(range(5))),np.int64)   # PM[q][r]=trial (4 = unseen)
LT=np.exp(np.arange(-128,128)/10.).astype(np.float32)
@nb.njit(fastmath=True)
def amat(D,Q,LT,back):  # A[g',4g+j] = sum_i Q[g',i] LR(i->j) (or j->i when back) + Q[g',4]
    N=len(Q); A=np.empty((N,4*N),np.float32)
    if not back:
        for g in range(N):
            a=A[g]; a[:]=Q[g,4]
            for i in range(4):
                w=Q[g,i]
                if w<1e-4: continue
                row=D[4*g+i]
                for j in range(4*N): a[j]+=w*LT[row[j]+128]
    else:
        for g in range(N): A[g,:]=Q[g,4]
        for j in range(4*N):
            row=D[j]
            for g in range(N):
                s=0.
                for i in range(4): s+=Q[g,i]*LT[row[4*g+i]+128]
                A[g,j]+=s
    return A
@nb.njit(fastmath=True)
def fmat(A,ptr,idx,val):  # F[4g+j, c] = sum_{g'!=g} W[g',c] A[g',4g+j] + 1 - sum W
    N=len(ptr)-1; F=np.empty((N,4*N),np.float32)
    for c in range(N):
        f=F[c]; t=0.
        for p in range(ptr[c],ptr[c+1]): t+=val[p]
        f[:]=max(1-t,0.)+1e-3
        for p in range(ptr[c],ptr[c+1]):
            a=A[idx[p]]; v=val[p]
            for j in range(4*N): f[j]+=v*a[j]
            g=idx[p]
            for j in range(4*g,4*g+4): f[j]+=v*(1-a[j])
    return F
@nb.njit(fastmath=True)
def perms(L,PM,ck):   # L[r][c,4g+j] = F*B ; -> log evidence E[g,c]
    N=L.shape[1]; E=np.empty((N,N),np.float32)
    for g in range(N):
        K=np.exp(ck[g])   # [trial,round]
        # subset DP over rounds: state = set of used trials (5 bits)
        for c in range(N):
            T=np.zeros(32); T[0]=1.
            for r in range(5):
                U=np.zeros(32)
                for s in range(32):
                    if T[s]==0: continue
                    for j in range(5):
                        if s>>j&1: continue
                        w=K[j,r] if j==4 else K[j,r]*L[r,c,4*g+j]
                        U[s|1<<j]+=T[s]*w
                T=U
            E[g,c]=np.log(T[31]+1e-30)
    return E
def csc(W,th=2e-3):
    W=np.where(W>th,W,0); ptr=np.zeros(N+1,np.int64); idx=[];val=[]
    for c in range(N): i=np.nonzero(W[:,c])[0]; idx.append(i); val.append(W[i,c]); ptr[c+1]=ptr[c]+len(i)
    return ptr,np.concatenate(idx).astype(np.int64),np.concatenate(val).astype(np.float32)
def marg(lF,ck):   # trial-round marginals from log messages [g,5 trials,5 rounds]
    X=lF+ck; s=sum(X[:,PM[:,r],r] for r in range(5)); s-=s.max(1,keepdims=True); w=np.exp(s); w/=w.sum(1,keepdims=True); Q=np.zeros_like(X)
    for r in range(5):
        for j in range(5): Q[:,j,r]=w[:,PM[:,r]==j].sum(1)
    return Q.astype(np.float32)
def evidence(D,R,q,ck,refine=1,dirs=(1,1)):
    """D int8 links of the session (groups of 4), R[r][a,b] order, q[g,c] identity posterior, ck[g,5,5] log clock. Returns log evidence [g,c] and the trial-round posterior."""
    from scipy import sparse; qs=sparse.csr_matrix(np.where(q>1e-3,q,0)); W1=[];W2=[]
    for r in range(5): Rr=sparse.csr_matrix(np.where(R[r]>1e-3,R[r],0)); W1.append((qs@Rr).toarray()); W2.append((qs@Rr.T).toarray())
    lM=np.zeros((N,5,5)); g4=np.arange(4*N)//4; Q1=Q2=marg(lM,ck)
    for it in range(refine+1):
        L=np.empty((5,N,4*N),np.float32); M1=np.zeros((N,5,5)); M2=np.zeros((N,5,5))
        for r in range(5):
            F=fmat(amat(D,Q1[:,:,r],LT,0),*csc(W1[r])); B=fmat(amat(D,Q2[:,:,r],LT,1),*csc(W2[r]))
            for M,X in((M1,F),(M2,B)): x=(q.T*X.reshape(N,N,4).transpose(2,0,1)).sum(1) if 0 else np.einsum('cg,cgj->gj',q.T.astype(np.float32),X.reshape(N,N,4)); M[:,:4,r]=np.log(x)
            L[r]=(F if dirs[0] else 1)*(B if dirs[1] else 1); del F,B
        if it<refine: a=marg(M1+M2,ck); Q1=a*np.exp(-M2); Q2=a*np.exp(-M1); Q1=(Q1/Q1.sum(1,keepdims=True)).astype(np.float32); Q2=(Q2/Q2.sum(1,keepdims=True)).astype(np.float32); 
    # note: A of a predecessor g' uses its rounds without its own successor message (Q1 drops the successor side = M2)
    return perms(L,PM,ck.astype(np.float64)),marg(M1+M2,ck)
