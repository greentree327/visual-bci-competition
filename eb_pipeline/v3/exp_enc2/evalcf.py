# held-out-char proxy on the exp_enc folds: FEV / 4-trial per-session 340-way Hungarian / pooled-16 Hungarian / pooled-16 top-1
# usage: evalcf.py TAG[,TAG2...] SEEDS(e.g. 0,1) [folds e.g. 0,1]   -> compares mean of the listed raw models with exp_enc cnn/krr/stack
import sys; sys.path.insert(0,'/home/user/work/exp_enc')
from common import *
tags=sys.argv[1].split(','); seeds=[int(x) for x in sys.argv[2].split(',')]; folds=[int(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else range(5)
BL=float(os.environ.get('BL','0.3'))
def calW(p,y,nb,ridge=10.0):
    n=len(p); pc=(p-p.mean(0)).reshape(n,-1,nb); yc=(y-y.mean(0)).reshape(n,-1,nb)
    G=np.einsum('cui,cuj->uij',pc,pc); H=np.einsum('cui,cuj->uij',pc,yc); lam=ridge*np.trace(G,axis1=1,axis2=2)/nb/n
    return torch.linalg.solve(torch.tensor(G+np.eye(nb)[None]*lam[:,None,None]),torch.tensor(H)).numpy(),p.mean(0),y.mean(0)
def appW(p,cal,nb):
    W,mp,my=cal; return (my+np.einsum('cui,uij->cuj',(p-mp).reshape(len(p),-1,nb),W).reshape(len(p),-1)).astype(np.float32)
res={}
for m in MICE:
    P0=np.load(OUT+f'pred_{m}.npz')
    for h in ['b5','w4']:
        Z,_,_=load_train(m,h)
        for f in folds:
            te=np.flatnonzero(FOLDS==f); tr=np.flatnonzero(FOLDS!=f); ps=proxy_set(f); loc=np.searchsorted(te,ps); Cs=fold_cov(m,h,f)
            fl=[f'raw/{t}_f{f}_s{s}.npz' for t in tags for s in seeds if os.path.exists(f'raw/{t}_f{f}_s{s}.npz')]
            if not fl: continue
            c2=np.mean([np.load(x)[f'te_{m}_{h}'] for x in fl],0)
            enc={'enc1_cnn':P0[f'{h}_cnn_cf'][:,te],'enc1_krr':P0[f'{h}_krr_cf'][:,te],'enc1_stack':P0[f'{h}_stack_cf'][:,te],'cnn2':c2,
                 f'cnn2+krr({BL})':(1-BL)*c2+BL*P0[f'{h}_krr_cf'][:,te]}
            for k,P in enc.items():
                fv=np.mean([fev(P[s],Z[s],te) for s in range(4)])
                per,ph,p1,_=ident([P[s][loc] for s in range(4)],[Z[s] for s in range(4)],ps,tr,'full',0.1,Cs=Cs)
                res.setdefault((m,h,k),[]).append([fv,np.mean(per),ph,p1]+list(per))
print('folds',list(folds),'models/fold',len(fl),'tags',tags)
for k,v in res.items():
    a=np.mean(v,0); print(f'{k[0]} {k[1]} {k[2]:16s} FEV {a[0]:.3f} id4 {a[1]:.3f} pooled16 hung {a[2]:.3f} top1 {a[3]:.3f} | id4 per session '+' '.join('%.3f'%x for x in a[4:]))
