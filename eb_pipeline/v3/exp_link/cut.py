"""Trials whose last ~80 samples are empty = end of a processing/recording block. Is it the same character (order shared)? and how large are the blocks?"""
import numpy as np; R='/home/user/data/official/'; N=2748; rng=np.random.default_rng(0)
def cnt(f,U):
    d=np.load(R+f,allow_pickle=False); t=d['spike_samples']; p=d['trial_ptr']; n=len(p)-1; tr=np.repeat(np.arange(n),np.diff(p)); C=lambda a,b:np.bincount(tr[(t>=a)&(t<b)],minlength=n).astype(float); return d,n,C,tr,t
def fit(z,lam):    # mixture: z=empty end; P(empty|normal)=p0(rate of the preceding window), estimated from control windows
    f=.06
    for _ in range(200): q=z*f/(f+(1-f)*lam); f=q.mean()
    return f,q
def cutprob(f,U,W=80):
    d,n,C,tr,t=cnt(f,U); pre=C(5900,7400); b=np.digitize(pre,np.quantile(pre,np.linspace(0,1,21)[1:-1])); z=C(7500-W,7500)==0; y=np.mean([(C(a,a+W)==0) for a in(6900,7000,7100,7200,7300)],0); lam=np.array([y[b==k].mean() for k in range(20)])[b]; ff,q=fit(z,lam); return d,ff,q
if __name__=='__main__':
    Q={}
    for m,U in(('mice1',134),('mice2',78)):
        for s in(1,2,3,4):
            w=[round(cutprob(f'train/{m}/session{s}.npz',U,W)[1],4) for W in(40,60,70,80,90,100)]; d,f,q=cutprob(f'train/{m}/session{s}.npz',U,78); Q[m,s]=(q,d['target']); print(m,s,'share of cut trials by window 40..100 samples',w,'| 1/share at 78: %.1f'%(1/f),flush=True)
        for f_ in(f'test/task1/{m}/session1.npz',f'test/task3/{m}/session1.npz',f'test/task2/{m}/session5.npz'): print('  ',f_,'share %.4f'%cutprob(f_,U,78)[1])
    ch={k:np.bincount(y,q,N) for k,(q,y) in Q.items()}; ks=list(ch)
    for i,a in enumerate(ks):
        o=[]
        for b in ks[i+1:]:
            x,y=ch[a]-ch[a].mean(),ch[b]-ch[b].mean(); r=(x*y).mean()/x.std()/y.std(); o.append('%s-%d %.2f (z %.0f)'%(b[0][-1],b[1],r,r*N**.5))
        print('correlation over characters',a,o)
