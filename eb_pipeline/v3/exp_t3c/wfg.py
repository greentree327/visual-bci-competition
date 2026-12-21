# wfg: WITHIN-FOLD (~550-way, mean of 5 folds) hold-out-repeat-3 proxy for CROSS-FITTED CNN priors that saw all repeats (exp_enc2 cnn2_cf,
# exp_gpu cf ensembles).  Clean because every candidate of a fold is unseen by the encoder that predicts it; KRR, re-stack and EB are refitted
# without the held-out repeat of the block's session (t3b convention: other sessions keep all 4 repeats).
# usage: wfg.py mouse s variant+variant..   variants: name = comma list of cf sources (cnn2, gall, ga48, gb64), prefix x: -> t3b EB, o: -> no KRR
from t3c import *
m=sys.argv[1]; s=int(sys.argv[2]); variants=sys.argv[3].split('+'); rep=3; VL=os.environ.get('VL','w4,b5').split(',')
keep=[np.arange(4)]*4; keep[s]=np.array([0,1,2]); GP='/home/user/work/exp_gpu/dl/siclink-enc-cf/'
def src(nm):
    if nm=='m5':
        import p2util; return cnn_mean([p2util.rawtag(t) for t in p2util.M5])[m]   # in-sample, repeat-3-blind (clean here)
    if nm=='cnn2': d=np.load(f'/home/user/work/exp_enc2/pred_{m}.npz'); return (d['w4_cnn2_cf'],d['b5_cnn2_cf'])
    d=np.load(GP+f'cf_{nm[1:]}_{m}.npz'); assert (d['folds']==FOLDS).all() and d['covered'].all(); return (d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
S={}; acc={}
for v in VL:
    Z,mu,sd=view_Z(m,v); x=Z[s][:,rep].reshape(2748,-1); Kcf=krr_cf(m,v,keep,f'px{s}'); t=time.time()
    for var in variants:
        kind,_,nms=var.rpartition(':'); nms=nms.split(',')
        for n in nms:
            if n not in S: S[n]=src(n)
        E=prior(m,v,keep,None,None if kind=='o' else Kcf,sep=[S[n] for n in nms]); LL=block_ll(m,s,keep,x,E,v,hier=(kind!='x'))
        acc[var]=acc.get(var,0)+LL/len(VL); print(m,s+1,v,f'{var:22s}',fmt(met_fold(LL)),f'{time.time()-t:.0f}s',flush=True)
for var,L in acc.items():
    print(m,s+1,'SET','+'.join(VL),f'{var:22s}',fmt(met_fold(L)),flush=True)
    np.save(C3+f'tmp/wfLL_{m}_{s}_{var.replace(":","-").replace(",","-")}_{"".join(VL)}.npy',L.numpy().astype(np.float32))
