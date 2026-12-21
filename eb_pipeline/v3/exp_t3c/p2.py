# p2: honest 2748-way hold-out-repeat-3 proxy LLs for a block; saves view-set sums per variant in tmp/.  usage: p2.py mouse s variant[,variant..]
#  variants:  k = krr4 + t3b EB ; kh = krr4 + hierarchical EB ; i:<tag,tag,..> = in-sample CNN ensemble (repeat-3-blind raw files TAG = name_seed) + krr4 + EB-h
#             s:<tags> = like i but every model is a separate regressor ; env VL=w4,b5 restricts the views
#             io:<tags> = in-sample CNN only (no KRR) ; ix:<tags> = same as i but t3b EB
from t3c import *
m=sys.argv[1]; s=int(sys.argv[2]); variants=sys.argv[3].split('+'); rep=3; K3=[np.array([0,1,2])]*4
SETS={'b5':('b5',),'w4b5':('w4','b5'),'v6':DEFVIEWS}
VL=os.environ.get('VL','').split(',') if os.environ.get('VL') else DEFVIEWS
SETS={k:v for k,v in SETS.items() if all(x in VL for x in v)}
def rawtag(t):
    nm,seed=t.rsplit('_',1)
    if nm.startswith('enc3:'): return load_raw3(nm[5:],seed)
    return load_raw(nm,-1,int(seed))
def load_raw3(tag,seed):
    d=np.load(f'/home/user/work/exp_enc3/raw/{tag}_s{seed}.npz'); return {mm:(d[f'{mm}_w4_in'],d[f'{mm}_b5_in']) for mm in MICE}
acc={}
for v in VL:
    Z,mu,sd=view_Z(m,v); x=Z[s][:,rep].reshape(2748,-1); Kcf=krr_cf(m,v,K3,'r3'); t=time.time()
    for var in variants:
        kind,_,tags=var.partition(':')
        mods=[rawtag(t_) for t_ in tags.split(',')] if tags else []
        cnn=cnn_mean(mods)[m] if tags and kind!='s' else None
        E=prior(m,v,K3,cnn,None if kind=='io' else Kcf,sep=[d[m] for d in mods] if kind=='s' else None); LL=block_ll(m,s,K3,x,E,v,hier=None if kind=='i0' else kind not in ('k','ix'))
        for sn,vs in SETS.items():
            if v in vs: acc[var,sn]=acc.get((var,sn),0)+LL/len(vs)
        print(m,s+1,v,f'{var:30s}',fmt(met(LL)),f'{time.time()-t:.0f}s',flush=True)
    import t3b as _T; _T._vz.clear()
    for (var,sn),L in acc.items():
        if v==SETS[sn][-1]:
            print(m,s+1,'SET',sn,f'{var:30s}',fmt(met(L)),flush=True)
            np.save(C3+f'tmp/pLL_{m}_{s}_{var.replace(":","-").replace(",","-")}_{sn}.npy',L.numpy().astype(np.float32))
