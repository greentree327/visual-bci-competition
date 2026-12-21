import numpy as np
def subpix(M):
    """M [2R+1,2R+1] score -> integer argmax (dy,dx) and parabola-refined"""
    R=M.shape[0]//2; i,j=np.unravel_index(M.argmax(),M.shape); r=[i-R,j-R]; o=[]
    for ax,(k,n) in enumerate([(i,M.shape[0]),(j,M.shape[1])]):
        if 0<k<n-1:
            a,b,c=(M[k-1,j],M[k,j],M[k+1,j]) if ax==0 else (M[i,k-1],M[i,k],M[i,k+1])
            o.append(r[ax]+0.5*(a-c)/(a-2*b+c))
        else: o.append(float(r[ax]))
    return (i-R,j-R),o
