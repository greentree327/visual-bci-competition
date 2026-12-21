import os; os.environ['NT']='1'
import sys; sys.path.insert(0,'/home/user/work/exp_enc'); sys.path.insert(0,'/home/user/work/exp_enc2')
from common import *
torch.set_num_threads(1)
E='/home/user/work/exp_enc2/'
# 1. s4-blind checkpoint
for tag in ['nos4_f-1_s0','p1_f-1_s0','p1_f0_s0']:
    d=torch.load(E+f'models/{tag}.pt',weights_only=False); st=d['state']; print(tag,d['cfg'],d['fold'],d['seed'],d['ep'])
    for k in ['th','th1','dW','g','b','b1']:
        v=st[k]; ax=1 if k in('th','th1') else 0
        print('  ',k,[f'{v.select(ax,s).abs().max().item():.4f}|{(v.select(ax,s)-(1 if k=="g" else 0)).abs().max().item():.4f}' for s in range(4)])
# 2. folds, duplicates
h=[hash(x.tobytes()) for x in IMG]; hc=[hash(x.tobytes()) for x in CAND]
from collections import defaultdict
dd=defaultdict(list)
for i,x in enumerate(h): dd[x].append(i)
dup=[v for v in dd.values() if len(v)>1]; print('dup train glyphs',len(dup),'cross-fold',sum(len(set(FOLDS[v]))>1 for v in dup))
print('cand identical to train glyph',len(set(h)&set(hc)))
# near duplicates: hamming distance across folds
A=IMG.reshape(2748,-1); G=A@A.T; n=A.sum(1); ham=n[:,None]+n[None]-2*G; np.fill_diagonal(ham,1e9)
cross=FOLDS[:,None]!=FOLDS[None]
print('min hamming cross-fold',np.where(cross,ham,1e9).min(),'pairs<10 px cross-fold',int((np.where(cross,ham,1e9)<10).sum()//2),'mean ink',n.mean())
C=CAND.reshape(340,-1); hc2=n[:,None]+C.sum(1)[None]-2*A@C.T; print('min hamming train-cand',hc2.min(),'pairs<10',int((hc2<10).sum()))
# 3. deliverables
for m in MICE:
    P=np.load(E+f'pred_{m}.npz'); print(m,'tag',P['tag'],'seeds',P['seeds'],'folds==FOLDS',(P['folds']==FOLDS).all())
    for k in P.files:
        v=P[k]
        if v.dtype.kind=='f': print('   ',k,v.shape,v.dtype,'finite',np.isfinite(v).all(),'absmax %.2f'%np.abs(v).max())
    for hh in ['b5','w4']:
        cf=np.zeros_like(P[f'{hh}_cnn2_cf'])
        for f in range(5):
            r=[np.load(E+f'raw/p1_f{f}_s{s}.npz') for s in (0,1)]
            assert all((x['te']==np.flatnonzero(FOLDS==f)).all() for x in r)
            cf[:,FOLDS==f]=np.mean([x[f'te_{m}_{hh}'] for x in r],0)
        print('  ',hh,'cf reproduces from raw: maxdiff',np.abs(cf-P[f'{hh}_cnn2_cf']).max())
        Z,mu,sd=load_train(m,hh); print('   mu/sd match cache stats',np.abs(mu-P[f'{hh}_mu']).max(),np.abs(sd-P[f'{hh}_sd']).max())
        Zr,mur,sdr=load_train_raw(m,hh) if hh=='b5' else (Z,mu,sd); print('   Z recomputed from cache maxdiff',np.abs(Zr-Z).max())
