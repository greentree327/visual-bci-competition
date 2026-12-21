# re-stacked priors for the native feature sets: per-unit cross-fitted linear map from encoder predictions (19 = stack heads; 38 = cnn & krr heads separately)
from lib import *
import e8_views as V
def map_prior2(m,Zv,nbv,keep,kinds=('stack',),lam=1.0,srcs=('w4','b5','b10')):
    U=MICE[m]; P=np.concatenate([pred(m,f'{f}_{k}_cf').reshape(4,2748,U,NB[f]) for k in kinds for f in srcs],-1)
    E=np.zeros((4,2748,U*nbv),np.float32)
    for s in range(4):
        Y=Zv[s][:,keep[s]].mean(1).reshape(2748,U,nbv)
        Xs=torch.as_tensor(np.concatenate([P[s],np.ones((2748,U,1),np.float32)],-1),dtype=torch.float64).permute(1,0,2)
        Yt=torch.as_tensor(Y,dtype=torch.float64).permute(1,0,2)
        for f in range(5):
            tr=torch.as_tensor(FOLDS!=f); A=Xs[:,tr]; G=A.transpose(1,2)@A+lam*torch.eye(A.shape[2],dtype=torch.float64); W=torch.linalg.solve(G,A.transpose(1,2)@Yt[:,tr])
            E[s][~tr.numpy()]=(Xs[:,~tr]@W).permute(1,0,2).reshape(-1,U*nbv).numpy()
    return E
if __name__=='__main__':
    acc={}
    for m,s in BLOCKS:
        for rep in (1,3):
            t0=time.time(); out={}; keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep)
            for fs in ('w4','b5'):
                Z=getZ(m,fs); tr=[Z[k] for k in range(4)]; tr[s]=np.delete(Z[s],rep,1); x=Z[s][:,rep]
                out[fs+'_nat']=base_ll(x,templates(tr,s,pred(m,f'{fs}_stack_cf'),NB[fs]))
                out[fs+'_m19']=base_ll(x,templates(tr,s,map_prior2(m,Z,NB[fs],keep),NB[fs]))
                out[fs+'_m38']=base_ll(x,templates(tr,s,map_prior2(m,Z,NB[fs],keep,('cnn','krr')),NB[fs]))
                out[fs+'_m38L']=base_ll(x,templates(tr,s,map_prior2(m,Z,NB[fs],keep,('cnn','krr'),lam=30.),NB[fs]))
            for k in ('nat','m19','m38','m38L'): out['ens_'+k]=(out['w4_'+k]+out['b5_'+k])/2
            for k,v_ in out.items(): r=met_fold(v_); acc.setdefault(k,[]).append(r)
            print(m,s+1,rep,' '.join(f"{k} {acc[k][-1]['top1']:.4f}/{acc[k][-1]['nll']:.3f}" for k in out),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
