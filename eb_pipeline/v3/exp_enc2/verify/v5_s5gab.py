# Label-free session-5 position with an independent encoder (Gabor KRR, 2-fold cross-fitted over chars, per-session readouts).
# Validation: train session 4 treated as unlabeled, using only readouts of sessions 1-3 (KRR per session -> truly blind).
import sys; m=sys.argv[1]; R=4; sys.argv=['x',m,'0','0','10']
src=open('/home/user/work/exp_enc2/verify/v3_gabor.py').read().split("def corr(")[0]; exec(src)
R=4; NR=700; rng=np.random.default_rng(5)
def zs(F): return (F-F.mean((0,1)))/(F.std((0,1))+1e-6)
def whit(F,h):
    r=(F-F.mean(1,keepdims=True)).reshape(-1,F.shape[-1]).astype(np.float64); C=r.T@r/(F.shape[0]*(F.shape[1]-1))
    Sg=(0.5*C+0.5*np.diag(np.diag(C)))/F.shape[1]+h*np.eye(len(C)); ev,V=torch.linalg.eigh(torch.tensor(Sg)); return ((V/ev.sqrt())@V.T).float()
d=np.load(O+f'train_{m}_4.npz'); o=np.argsort(d['y'],kind='stable'); F4=zs(feat(d['X'][o]).reshape(2748,4,-1)); F5=zs(feat(np.load(O+f't2_{m}_5.npz')['X']))
i4=rng.choice(2748,NR,replace=False); p5=rng.permutation(2748)
T={'train s4 (unlabeled)':(torch.tensor(F4[i4].mean(1))@whit(F4,.03)),'session 5 rows a':(torch.tensor(F5[p5[:NR]].mean(1))@whit(F5,.03)),'session 5 rows b':(torch.tensor(F5[p5[NR:2*NR]].mean(1))@whit(F5,.03)),'session 5 rows c':(torch.tensor(F5[p5[2*NR:3*NR]].mean(1))@whit(F5,.03))}
Lw={'train s4 (unlabeled)':whit(F4,.03)}; L5=whit(F5,.03)
mdl=[]; 
for tr,te in ((A,B),(B,A)):
    Ftr=samp(dense(IMG[tr]),0,0); mu=Ftr.mean(0); Ftr=Ftr-mu; K=(Ftr@Ftr.T).double(); n=len(tr)
    al=torch.linalg.solve(K+10*K.diagonal().mean()*torch.eye(n,dtype=torch.float64),torch.tensor(Y[:,tr].transpose(1,0,2).reshape(n,-1),dtype=torch.float64)).float()
    mdl.append((te,mu,Ftr.T@al,dense(IMG[te])))
ML={k:np.zeros((2*R+1,2*R+1,4)) for k in T}; D=Y.shape[-1]
for dy in range(-R,R+1):
    for dx in range(-R,R+1):
        P=torch.zeros(2748,4,D)
        for te,mu,Wt,Dte in mdl: P[te]=((samp(Dte,dy,dx)-mu)@Wt).reshape(len(te),4,D)
        for k,xw in T.items():
            L=Lw.get(k,L5)
            for r in range(4):
                t=(P[:,r]-P[:,r].mean(0))@L; LL=xw@t.T-0.5*(t**2).sum(1)[None]; ML[k][dy+R,dx+R,r]=torch.logsumexp(LL,1).mean().item()
    print('dy',dy,flush=True)
np.savez(f'/home/user/work/exp_enc2/verify/s5gab_{m}.npz',**{k.replace(' ','_'):v for k,v in ML.items()})
def peak(g):
    i,j=np.unravel_index(g.argmax(),g.shape); out=[]
    for ax,k in ((0,i),(1,j)):
        if 0<k<g.shape[ax]-1:
            a,b,c=(g[k-1,j],g[k,j],g[k+1,j]) if ax==0 else (g[i,k-1],g[i,k],g[i,k+1]); out.append(k-R+0.5*(a-c)/(a-2*b+c))
        else: out.append(float(k-R))
    return out
for k,v in ML.items():
    print(m,k,'shift relative to the position of session r (dx,dy): '+' '.join('r=s%d (%+.2f,%+.2f) gain %.3f'%(r+1,peak(v[:,:,r])[1],peak(v[:,:,r])[0],v[:,:,r].max()-v[R,R,r]) for r in range(4)))
