"""Per-trial cut classes (window end 7500 / 7421 / 7341) and the log LR that i,j are the two halves of ONE sync interval (same class)."""
import numpy as np
O='/home/user/data/official/'
def cutlik(files):
    """rows = concatenated trials; returns L (n,3) likelihood relative to 'not cut', and class prior f (EM). Emptiness prob. of a window depends on the trial's own rate."""
    L=[];last=[];Y=[]
    CN=[];PR=[]
    for f in files:
        d=np.load(O+f+'.npz',allow_pickle=False);p=d['trial_ptr'];t=d['spike_samples'];n=len(p)-1;tr=np.repeat(np.arange(n),np.diff(p))
        la=np.full(n,-1);np.maximum.at(la,tr,t);C=lambda a,b:np.bincount(tr[(t>=a)&(t<b)],minlength=n)
        E=[[C(a,a+W)==0 for a in range(5200,7180-W,40)] for W in(79,159)]
        o=np.argsort(d['target'],kind='stable') if 'target' in d.files else np.arange(n)
        PR.append(C(5200,7180).astype(float)[o]);last.append(la[o]);CN.append(np.array([[np.mean(x,0)] for x in E])[:,0][:,o])
    PR=np.concatenate(PR);last=np.concatenate(last);CN=np.concatenate(CN,1);n=len(PR)
    r=np.argsort(np.argsort(PR,kind='stable'));b=r*50//n
    lam=np.stack([np.maximum(np.array([CN[k][b==x].mean() for x in range(50)])[b],1e-4) for k in(0,1)],1)
    L=np.stack([np.ones(n),(last<=7420)/lam[:,0],(last<=7340)/lam[:,1]],1)
    f=np.array([.93,.06,.01])
    for _ in range(500): q=L*f;q/=q.sum(1,keepdims=True);f=q.mean(0)
    return L,f,q
def parts(L,f): # LRw_ij = sum_k f_k L_ik L_jk/(s_i s_j) = A@A.T
    return L*np.sqrt(f)/(L@f)[:,None]
if __name__=='__main__':
    E='/home/user/work/exp_link/';rng=np.random.default_rng(0);tot={}
    for m in('mice1','mice2'):
        for s in(1,2,3,4):
            L,f,q=cutlik([f'train/{m}/session{s}']);A=parts(L,f);z=np.load(E+f'ol_{m}_{s}.npz');i,j,w=z['i'],z['j'],z['w']
            def ev(jj,pi): x=pi*((A[i]*A[jj]).sum(1)-1);return np.log1p(np.bincount(i,w*x,minlength=len(L))).sum()
            j2=j//4*4+(j%4+rng.integers(1,4,len(j)))%4;i2=None
            print(m,s,'class shares',f.round(4),'sum w %.0f'%w.sum(),'evidence (nats) at pi=.1 .25 .5 .75 1:',[round(ev(j,p),1) for p in(.1,.25,.5,.75,.999)],'| wrong repeat',[round(ev(j2,p),1) for p in(.1,.25,.5)],'| mean info if known pair: %.3f nats'%((A@(A.T@(A*0+0)) if 0 else 0) or np.mean([np.log((A[a]*A).sum(1))@((A[a]*A).sum(1))/len(A) for a in range(0,len(A),20)])),flush=True)
