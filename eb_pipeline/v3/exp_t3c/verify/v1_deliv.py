# verifier: deliverable integrity. independent sinkhorn; hung/argmax/mbr_hung reproduce from LL; ids == cache; row-index leak checks
import sys,numpy as np,torch
torch.set_num_threads(1)
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
D='/home/user/work/exp_t3c/'; O='/home/user/work/cache/'
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128
def sk(L,T,it=200):
    L=torch.as_tensor(L,dtype=torch.float64)/T; u=torch.zeros(L.shape[0],1,dtype=torch.float64); v=torch.zeros(1,L.shape[1],dtype=torch.float64)
    for _ in range(it):
        u=-torch.logsumexp(L+v,1,keepdim=True); v=-torch.logsumexp(L+u,0,keepdim=True)
    return torch.exp(L+u+v).numpy()
for m in ('mice1','mice2'):
    for s in range(1,5):
        d=np.load(D+f't3_{m}_{s}.npz'); c=np.load(O+f't3_{m}_{s}.npz'); L=d['LL']
        tr=np.load(O+f'train_{m}_{s}.npz'); 
        ok=dict(shape=L.shape==(2748,2748) and L.dtype==np.float32, finite=bool(np.isfinite(L).all()), ids=bool((d['ids']==c['ids']).all()), n=len(c['ids']),
                perm=len(set(d['assign'].tolist()))==2748, asg_is_mbr=bool((d['assign']==d['mbr_hung']).all()))
        h=linear_sum_assignment(-L.astype(np.float64))[1]; ok['hung']=float((h==d['hung']).mean())
        P=sk(L,float(d['T'])); ok['argmax']=float((P.argmax(1)==d['argmax']).mean()); ok['maxp_err']=float(np.abs(P.max(1)-d['maxp']).max())
        o=DC.decide(L,G,mode='mbr_hung',T=float(d['T'])); ok['mbr_hung']=float((o['assign']==d['mbr_hung']).mean())
        a=d['assign']; ok['asg==row']=float((a==np.arange(2748)).mean()); ok['corr(asg,row)']=round(float(np.corrcoef(a,np.arange(2748))[0,1]),3)
        ok['argmax distinct']=len(set(d['argmax'].tolist())); ok['LLrange']=(float(L.min()),float(L.max())); ok['rowstd']=float(L.std(1).mean())
        b=np.load(f'/home/user/work/exp_t3b/t3_{m}_{s}.npz'); ok['agree_t3b']=float((b['assign']==a).mean()) if 'assign' in b.files else None
        ok['meta']=(str(d['rule']),float(d['T']),list(d['views']),str(d['prior'])); ok['train_y_bal']=bool((np.bincount(tr['y'],minlength=2748)==4).all())
        print(m,s,ok,flush=True)
