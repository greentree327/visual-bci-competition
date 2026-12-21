# (a) regenerate delivered LL for mice2 (all 4 sessions) from t3b code + current exp_enc2 pred file, compare with the saved files
# (b) within-fold (550-way) check of the DELIVERED configuration (6 views, cnn2) vs round-1-equivalent (native exp_enc stack prior, w4+b5) on fresh blocks/reps
import sys,time
sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import *
torch.set_num_threads(1)
part=sys.argv[1]
if part=='a':
    m='mice2'; ALL=[np.arange(4)]*4; cnn=cnn_heads(m,'/home/user/work/exp_enc2/pred_%s.npz'%m); LL=[0]*4
    for v in DEFVIEWS:
        Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; E=view_prior(m,v,ALL,cnn)
        for s in range(4):
            d=np.load(O+f't3_{m}_{s+1}.npz'); x=(vfeat(d['X'],v)-mu[s])/sd[s]; LL[s]=LL[s]+view_ll(None,Z,nbv,s,ALL,x,E=E)/len(DEFVIEWS)
    for s in range(4):
        z=np.load(HERE+f't3_{m}_{s+1}.npz')['LL']; L=LL[s].numpy().astype(np.float32); print('regen',m,s+1,'max abs diff',np.abs(z-L).max(),'argmax agree',(z.argmax(1)==L.argmax(1)).mean(),flush=True)
else:
    acc={}
    import t3b as TBm, gc
    for m,s,rep in [(('mice1',1,1),('mice2',2,0),('mice1',2,0),('mice2',1,2))[int(i)] for i in sys.argv[2].split(',')]:
        TBm._vz.clear(); TBm._raw.clear(); gc.collect()
        keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep); xraw=raw_train(m)[s][:,rep]; t0=time.time()
        d1=np.load(ENC+f'pred_{m}.npz'); r1=0
        for v in ('w4','b5'):
            Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; x=(vfeat(xraw,v)-mu[s])/sd[s]; r1=r1+0.5*view_ll(None,Z,nbv,s,keep,x,E=d1[f'{v}_stack_cf'])
        c2=cnn_heads(m,'/home/user/work/exp_enc2/pred_%s.npz'%m); c1=cnn_heads(m)
        L2=t3_ll2(m,s,keep,xraw,c2,ret_views=True); L1=t3_ll2(m,s,keep,xraw,c1,views=('w4','b5'))
        out={'r1equiv_stack_w4b5':r1,'new_cnn1_w4b5':L1,'new_cnn2_w4b5':0.5*(L2['w4']+L2['b5']),'new_cnn2_6views(delivered cfg)':sum(L2.values())/6}
        for k,L in out.items(): r=met_fold(L); acc.setdefault(k,[]).append(r); print(m,s+1,'rep',rep,f'{k:32s}',fmt(r),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',f'{k:32s}',fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
