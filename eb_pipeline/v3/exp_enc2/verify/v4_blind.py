# Independent re-run of the session-4-blind T2-style proxy + label-free shift stability (own decode code, fresh permutation).
import os,sys; os.environ['OMP_NUM_THREADS']='1'
import numpy as np, torch; torch.set_num_threads(1)
O='/home/user/work/cache/'; E='/home/user/work/exp_enc2/'; R=3
ED={'b5':([8,16,25,33,42,50],.375),'w4':([9,19,29,39,50],0.)}
def feat(X,fs):
    e,off=ED[fs]; Xf=X.astype(np.float32); return np.sqrt(np.stack([Xf[...,a:b].sum(-1) for a,b in zip(e[:-1],e[1:])],-1)+off).reshape(*X.shape[:-2],-1)
def zs(F): return (F-F.mean((0,1)))/(F.std((0,1))+1e-6)
def whit(F,h,full=True):
    r=(F-F.mean(1,keepdims=True)).reshape(-1,F.shape[-1]).astype(np.float64); C=r.T@r/(F.shape[0]*(F.shape[1]-1))
    Sg=((0.5*C+0.5*np.diag(np.diag(C))) if full else np.diag(np.diag(C)))/F.shape[1]+np.diag(h)
    ev,V=torch.linalg.eigh(torch.tensor(Sg)); return ((V/ev.sqrt())@V.T).float()
def LLm(T,x,L):
    t=torch.tensor(T-T.mean(0)).float()@L; xw=torch.tensor(x).float()@L
    return xw@t.T-0.5*(t**2).sum(1)[None]-0.5*(xw**2).sum(1)[:,None]
def ml(T,x,L): return torch.logsumexp(LLm(T,x,L),1).mean().item()
def peak(g):
    i,j=np.unravel_index(g.argmax(),g.shape); out=[]
    for ax,k in ((0,i),(1,j)):
        if 0<k<g.shape[ax]-1:
            a,b,c=(g[k-1,j],g[k,j],g[k+1,j]) if ax==0 else (g[i,k-1],g[i,k],g[i,k+1]); out.append(k-R+0.5*(a-c)/(a-2*b+c))
        else: out.append(float(k-R))
    return out
def load_tr(m,s,fs):
    d=np.load(O+f'train_{m}_{s}.npz'); o=np.argsort(d['y'],kind='stable'); return zs(feat(d['X'][o],fs).reshape(2748,4,-1))
mode=sys.argv[1]
for m in ['mice1','mice2']:
  if mode=='blind':
    fs='b5'; z=np.load(E+f's4blind_{m}.npz'); act=list(z['active_sessions']); G=z['b5_shift'][:,:,4].astype(np.float32); own=z['b5_own']; assert act==[0,1,2]
    print(m,'s4blind model',z['model'],'finite',np.isfinite(G).all(),np.isfinite(own).all(),'| untrained readout 3 under common transform differs from shared:',float(np.abs(z['b5_shift'][3,3,3].astype(np.float32)-G[3,3]).mean()))
    Zs=[load_tr(m,s,fs) for s in (1,2,3)]; Y=np.stack([a.mean(1) for a in Zs]); res=Y-own[:3]
    nv=np.mean([a.var(1,ddof=1).mean(0) for a in Zs],0); sig=nv/12
    tau2=np.maximum(np.mean([(res[a]*res[b]).mean(0) for a in range(3) for b in range(3) if a<b],0),0); Gn=tau2/(tau2+sig); rbar=res.mean(0)
    F=load_tr(m,4,fs)
    for hname,h in [('h=const .013 (no cross-fit file used)',np.full(F.shape[-1],.013))]:
        for seed in (101,202):
            rng=np.random.default_rng(seed); perm=rng.permutation(2748); Fp=F[perm]; x=Fp.mean(1); L=whit(Fp,h)
            # label-free shift from rows of half 0, accuracy on half 1 and on all
            hf=np.arange(2748)%2
            mlg=np.array([[ml(G[i,j],x[hf==0],L) for j in range(7)] for i in range(7)]); bi,bj=np.unravel_index(mlg.argmax(),mlg.shape)
            mlg1=np.array([[ml(G[i,j],x[hf==1],L) for j in range(7)] for i in range(7)])
            out=[]
            for nm,T,hv in [('R raw',Y.mean(0),sig+.2*h),('A0',G[3,3],h),('A',G[bi,bj],h),('B0',G[3,3]+Gn*rbar,h*(1-Gn)+.2*h),('B',G[bi,bj]+Gn*rbar,h*(1-Gn)+.2*h)]:
                a=LLm(T,x,whit(Fp,hv)).argmax(1).numpy(); out.append(f'{nm} all {np.mean(a==perm):.3f} half1 {np.mean((a==perm)[hf==1]):.3f} wrongtruth {np.mean(a==np.roll(perm,1)):.4f}')
            print(f'  {m} {hname} seed {seed}: label-free shift half0 (dy,dx)=({bi-R:+d},{bj-R:+d}) subpx ({peak(mlg)[0]:+.2f},{peak(mlg)[1]:+.2f}); half1 subpx ({peak(mlg1)[0]:+.2f},{peak(mlg1)[1]:+.2f}) | '+' | '.join(out),flush=True)
        # labelled best shift (oracle, for reference): FEV-like corr of shared readout with session-4 char means
        y4=F.mean(1); cg=np.array([[np.mean([np.corrcoef(G[i,j][:,k],y4[:,k])[0,1] for k in range(0,F.shape[-1],7)]) for j in range(7)] for i in range(7)])
        print(f'  {m} labelled (oracle) position of session 4 in the blind model gauge: (dy,dx)=({peak(cg)[0]:+.2f},{peak(cg)[1]:+.2f})')
  else:
    for fs in ['b5','w4']:
        z=np.load(E+f's5_{m}.npz'); G5=z[f's5_{fs}_shift']; print(m,fs,'s5 grid',G5.shape,'finite',np.isfinite(G5).all(),'delta_fit',z['delta_fit'], 'fit==? zero-shift grid centre vs s5_zero (scale differs)',float(np.abs(G5[3,3].astype(np.float32)-z[f's5_{fs}_zero']).mean()))
        d=np.load(O+f't2_{m}_5.npz'); F=zs(feat(d['X'],fs)); x=F.mean(1); h=np.full(F.shape[-1],.013); rng=np.random.default_rng(7)
        for full in (True,False):
            L=whit(F,h,full)
            for ro in ([4,0,1,2,3] if (full and fs=='b5') else [4]):
                rowml=np.array([[torch.logsumexp(LLm(G5[i,j,ro].astype(np.float32),x,L),1).numpy() for j in range(7)] for i in range(7)])   # 7,7,2748
                g=rowml.mean(2); pk=peak(g); bs=[]
                for b in range(200):
                    idx=rng.integers(0,2748,2748); bs.append(peak(rowml[:,:,idx].mean(2)))
                bs=np.array(bs)
                print(f'  {m} {fs} {"fullcov" if full else "diag"} readout {ro if ro<4 else "shared"}: session-5 (dy,dx) = ({pk[0]:+.2f},{pk[1]:+.2f}) bootstrap sd ({bs[:,0].std():.2f},{bs[:,1].std():.2f}); ML gain vs 0: {g.max()-g[3,3]:.3f}; at edge: {bool(max(abs(np.array(np.unravel_index(g.argmax(),g.shape))-3))==3)}',flush=True)
