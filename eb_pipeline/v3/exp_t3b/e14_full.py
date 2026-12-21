# full-recipe proxy (hold out repeat 3): per view and cumulative ensemble.
#  'ck' = [CNN (exp_enc, trained on all repeats -> evaluate WITHIN FOLD only), own KRR x4 (fitted without the held-out repeat)]
#  'k'  = own KRR x4 only -> every fitted quantity excludes the held-out repeat -> honest 2748-way; ensemble LL saved for the OCF proxy
from t3b import *
if __name__=='__main__':
    acc={}; rep=3
    for m,s in BLOCKS:
        cnn=cnn_heads(m); keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep); xraw=raw_train(m)[s][:,rep]; t0=time.time()
        Lck=t3_ll2(m,s,keep,xraw,cnn,ret_views=True); Lk=t3_ll2(m,s,keep,xraw,None,ret_views=True)
        out={}; ack=0; ak=0
        for i,v in enumerate(DEFVIEWS):
            ack=ack+Lck[v]; ak=ak+Lk[v]; out[f'ck_{v}']=met_fold(Lck[v]); out[f'ck_ens{i+1}']=met_fold(ack/(i+1)); out[f'k_{v}_2748']=met(Lk[v]); out[f'k_ens{i+1}_2748']=met(ak/(i+1))
        np.save(HERE+f'proxyLL_k_{m}_{s}_{rep}.npy',(ak/len(DEFVIEWS)).numpy().astype(np.float32)); np.save(HERE+f'proxyLL_ck_{m}_{s}_{rep}.npy',(ack/len(DEFVIEWS)).numpy().astype(np.float32))
        for k,r in out.items(): acc.setdefault(k,[]).append(r); print(m,s+1,k,fmt(r),flush=True)
        print('time',time.time()-t0,flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
