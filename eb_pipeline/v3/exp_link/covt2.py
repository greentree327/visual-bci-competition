"""Task-2 proxy (session 4 unseen): noise covariance from more trials. usage: covt2.py MOUSE (HEAD=b5|w4)"""
import sys; from st2c import *; m=sys.argv[1]; t=3; h1=HEAD; t0=time.time(); d=load(m,t); mi=d['mi']; ns=3; p=np.load(f"{D_}cache/prep_{m}_{t}_gpu_blind{'_w4' if h1=='w4' else ''}.npz"); g=np.load(D_+f'cache/g2_{m}_{t}.npz'); E,own,h=p['E'],p['own'],p['h']; U=UL[mi]
Es,Et=own.astype(np.float64),E[:ns].mean(0).astype(np.float64)
if h1=='b5': Es=.8*Es+.2*g['ridge_src']; Et=.8*Et+.2*g['ridge_t']
res=d['Y']-Es; tau2=np.maximum(np.mean([(res[a]*res[b]).mean(0) for a in range(ns) for b in range(ns) if a<b],0),0); G=tau2/(tau2+d['V'].mean(0)/(4*ns)); T0=Et+G*res.mean(0)
C0=d['C'].astype(np.float64); sd0=np.sqrt(np.diag(C0)); Z,_,_=load_train(m,h1); cor=lambda C:C/np.sqrt(np.outer(np.diag(C),np.diag(C))); Cs=np.mean([cor(noise_cov(Z[k].astype(np.float32)).astype(np.float64)) for k in range(3)],0)
C1=[]
for s in range(3):
    q=np.load(f'/home/user/data/official/test/task1/{m}/session{s+1}.npz',allow_pickle=False); pt=q['trial_ptr']; n=len(pt)-1; X=np.zeros((n,U,50),np.uint8); np.add.at(X,(np.repeat(np.arange(n),np.diff(pt)),q['unit_index'],q['spike_samples']//150),1); f=feat(X.reshape(340,20,U,50),h1); r=(f-f.mean(1,keepdims=True)).reshape(6800,-1).astype(np.float64); C1.append(cor(r.T@r+1e-9*np.eye(r.shape[1])))
C1=np.mean(C1,0); off=~np.eye(len(C0),dtype=bool); print(m,h1,'correlation of the off-diagonal entries: session 4 vs others %.3f, vs Task 1 %.3f'%(np.corrcoef(cor(C0)[off],Cs[off])[0,1],np.corrcoef(cor(C0)[off],C1[off])[0,1]),f'{time.time()-t0:.0f}s',flush=True); re=lambda K:K*np.outer(sd0,sd0); I=np.arange(2748)
import lib2c,st2c
def ev(C,a,lab):
    w_=lambda C_,hv,n=4,a_=None,ridge=0.0,**k:lib2c_w(C_,hv,n,a,ridge); st2c.whitener=w_; dd=dict(d); dd['C']=C; LL,Tt,_=self_train2(dd,T0,h,B=p['B'][:,:,:96],G=g['G2'].astype(np.float64),truth=None,verbose=0,rounds=6,temp=2.,lamB=3000.,lamG=5e5); L=torch.tensor(LL); tr=torch.tensor(d['truth']); nl=min((-torch.log_softmax(L*b,1)[torch.arange(2748),tr].mean().item(),b) for b in(.4,.5,.6,.7,.8,.9,1.,1.15,1.3)); print(m,h1,f'{lab:34s} a={a:.2f} top1 {(LL.argmax(1)==d["truth"]).mean():.4f} nll {nl[0]:.4f} (scale {nl[1]})',f'{time.time()-t0:.0f}s',flush=True)
lib2c_w=lib2c.whitener
ev(C0,.5,'now'); c0=cor(C0)
for w,lab in(((1/4,3/4,0),'all sessions'),((.4,.35,.25),'session 4 x .4 + others + Task 1')):
    K=re(w[0]*c0+w[1]*Cs+w[2]*C1)
    for a in(.5,.7,.85): ev(K,a,lab)
