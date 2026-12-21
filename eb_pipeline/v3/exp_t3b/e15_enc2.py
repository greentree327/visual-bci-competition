# within-fold check (rep 3) of the final recipe with the exp_enc CNN vs the exp_enc2 CNN (both trained on all repeats -> within-fold only)
from t3b import *
acc={}; rep=3; vs=tuple(sys.argv[1].split(',')) if len(sys.argv)>1 else DEFVIEWS
for m,s in BLOCKS:
    keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep); xraw=raw_train(m)[s][:,rep]; t0=time.time()
    for nm,cnn in (('cnn1',cnn_heads(m)),('cnn2',cnn_heads(m,'/home/user/work/exp_enc2/pred_%s.npz'%m))):
        L=t3_ll2(m,s,keep,xraw,cnn,views=vs,tagfn=lambda v: f'px_{m}_{s}_{rep}_{v}'); r=met_fold(L); acc.setdefault(nm,[]).append(r); print(m,s+1,nm,fmt(r),f'{time.time()-t0:.0f}s',flush=True)
        if nm=='cnn2' and vs==DEFVIEWS: np.save(HERE+f'proxyLL_ck2_{m}_{s}_{rep}.npy',L.numpy().astype(np.float32))
for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
