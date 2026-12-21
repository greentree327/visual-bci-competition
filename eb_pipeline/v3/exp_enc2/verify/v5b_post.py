import numpy as np,re
POS={'mice1':np.array([[-3.375,.59],[-1.165,1.865],[2.965,-2.35],[1.575,-.105]]),'mice2':np.array([[.315,-2.26],[-.58,2.46],[.14,-.515],[.12,.315]])}  # Gabor labelled positions (dx,dy), mean of the two splits
def peak(g,R=4):
    i,j=np.unravel_index(g.argmax(),g.shape); out=[]
    for ax,k in ((0,i),(1,j)):
        if 0<k<g.shape[ax]-1:
            a,b,c=(g[k-1,j],g[k,j],g[k+1,j]) if ax==0 else (g[i,k-1],g[i,k],g[i,k+1]); out.append(k-R+0.5*(a-c)/(a-2*b+c))
        else: out.append(float(k-R))
    return out[::-1]
for m in POS:
    z=np.load(f'/home/user/work/exp_enc2/verify/s5gab_{m}.npz'); p=POS[m]
    for k in z.files:
        est=np.array([peak(z[k][:,:,r]) for r in range(4)]); rs=[0,1,2] if 's4' in k else [0,1,2,3]; out=[]
        for ax in (0,1):
            x=p[rs,ax]; y=est[rs,ax]; A=np.stack([x,np.ones(len(rs))],1); (sl,ic),*_=np.linalg.lstsq(A,y,rcond=None); out.append((-sl,ic/-sl if abs(sl)>1e-6 else np.nan))
        print(f'{m} {k}: shrink factor a (dx,dy)=({out[0][0]:.2f},{out[1][0]:.2f}); implied position (dx,dy) in mean-of-s1-4 gauge = ({out[0][1]:+.2f},{out[1][1]:+.2f})'+(f'   [truth, Gabor labelled: ({p[3,0]:+.2f},{p[3,1]:+.2f})]' if 's4' in k else ''))
