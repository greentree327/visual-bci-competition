# extra temporal views with priors mapped linearly (per unit, cross-fitted over char folds) from the exp_enc stack predictions [w4,b5,b10]
from lib import *
from e6_pois import raw
VIEWS={'c6':([8,15,22,29,36,43,50],0.375),'c3':([8,22,36,50],0.375),'s5':([10,18,26,34,42,50],0.375),'c8':([8,13,18,23,28,33,38,44,50],0.375),'e4':([6,17,28,39,50],0.375)}
def vfeat(X,v):
    e,off=VIEWS[v]; Xf=X.astype(np.float32); return np.sqrt(np.stack([Xf[...,a:b].sum(-1) for a,b in zip(e[:-1],e[1:])],-1)+off).reshape(*X.shape[:-2],-1)
def view_Z(m,v):
    Zr=np.stack([vfeat(raw(m)[s],v) for s in range(4)]); mu=Zr.mean((1,2)); sd=Zr.std((1,2))+1e-6; return (Zr-mu[:,None,None])/sd[:,None,None],mu,sd
def map_prior(m,Zv,nbv,keep=None,lam=1.0,srcs=('w4','b5','b10')):
    """Zv (4,N,R,Dv) (R may exclude the held-out repeat for session s via keep list of repeat index arrays). returns E (4,N,Dv) cross-fitted over FOLDS"""
    U=MICE[m]; P=np.concatenate([pred(m,f'{f}_stack_cf').reshape(4,2748,U,NB[f]) for f in srcs],-1)   # (4,N,U,19)
    E=np.zeros((4,2748,U*nbv),np.float32)
    for s in range(4):
        Y=(Zv[s] if keep is None else Zv[s][:,keep[s]]).mean(1).reshape(2748,U,nbv)
        Xs=torch.as_tensor(np.concatenate([P[s],np.ones((2748,U,1),np.float32)],-1),dtype=torch.float64).permute(1,0,2)   # (U,N,20)
        Yt=torch.as_tensor(Y,dtype=torch.float64).permute(1,0,2)
        for f in range(5):
            tr=torch.as_tensor(FOLDS!=f); A=Xs[:,tr]; G=A.transpose(1,2)@A+lam*torch.eye(A.shape[2],dtype=torch.float64); W=torch.linalg.solve(G,A.transpose(1,2)@Yt[:,tr])
            E[s][~tr.numpy()]=(Xs[:,~tr]@W).permute(1,0,2).reshape(-1,U*nbv).numpy()
    return E
if __name__=='__main__':
    from e4_base import run
    acc={}; vs=sys.argv[1].split(',')
    for m,s in BLOCKS:
        ZV={v:view_Z(m,v)[0] for v in vs}
        for rep in (1,3):
            t0=time.time(); L={}
            for fs in ('w4','b5'): tp,x=run(m,s,rep,fs); L[fs]=base_ll(x,tp)
            keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep)
            for v in vs:
                nbv=len(VIEWS[v][0])-1; Z=ZV[v]; E=map_prior(m,Z,nbv,keep); tr=[Z[k] for k in range(4)]; tr[s]=np.delete(Z[s],rep,1)
                tp=templates(tr,s,E,nbv); L[v]=base_ll(Z[s][:,rep],tp)
            out=dict(L); out['w4+b5']=(L['w4']+L['b5'])/2
            for v in vs: out['w4+b5+'+v]=(L['w4']+L['b5']+L[v])/3
            out['all']=sum(L.values())/len(L)
            for k,v_ in out.items(): r=met_fold(v_); acc.setdefault(k,[]).append(r)
            print(m,s+1,rep,' '.join(f"{k} {acc[k][-1]['top1']:.4f}/{acc[k][-1]['nll']:.3f}" for k in out),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
