# re-stack variants for b5: residual-form ridge (shrinks to the native stack) and cross-unit PC features of the encoder predictions
from lib import *
def predictors(m,s,kinds=('cnn','krr'),srcs=('w4','b5','b10'),npc=0,both=False):
    U=MICE[m]; P=np.concatenate([pred(m,f'{f}_{k}_cf')[s].reshape(2748,U,NB[f]) for k in kinds for f in srcs],-1)   # (N,U,38)
    pcs=None
    if npc>0:
        A=torch.as_tensor(P.reshape(2748,-1),dtype=torch.float64)
        if both:
            m2=[q for q in MICE if q!=m][0]
            A=torch.cat([A,torch.as_tensor(np.concatenate([pred(m2,f'{f}_{k}_cf')[s] for k in kinds for f in srcs],-1),dtype=torch.float64)],1)
        fn=f'/home/user/work/exp_t3b/pcs_{m}_{s}_{int(both)}.npy'
        if os.path.exists(fn): pcs=np.load(fn)[:,:npc]
        else:
            A=((A-A.mean(0))/(A.std(0)+1e-6)).float(); ev,V=torch.linalg.eigh((A@A.T).double()); pcs=(V.flip(1)[:,:200]*np.sqrt(2748)).numpy().astype(np.float32); np.save(fn,pcs); pcs=pcs[:,:npc]
    return P,pcs
def restack(m,Zv,nbv,keep,base=None,lam=30.,npc=0,lam_pc=30.,both=False,scale=1.0):
    """cross-fitted (char folds) per-unit ridge from encoder predictions to training-trial means. base: (4,N,D) native prior -> residual form."""
    U=MICE[m]; E=np.zeros((4,2748,U*nbv),np.float32)
    for s in range(4):
        P,pcs=predictors(m,s,npc=npc,both=both); P=P/scale
        Y=Zv[s][:,keep[s]].mean(1); 
        if base is not None: Y=Y-base[s]
        Yt=torch.as_tensor(Y.reshape(2748,U,nbv),dtype=torch.float64).permute(1,0,2)
        cols=[torch.as_tensor(P,dtype=torch.float64).permute(1,0,2),torch.ones(U,2748,1,dtype=torch.float64)]; lams=[lam]*P.shape[2]+[1e-6]
        if pcs is not None: cols.append(torch.as_tensor(pcs,dtype=torch.float64)[None].expand(U,-1,-1)); lams+=[lam_pc]*npc
        Xs=torch.cat(cols,2); Lm=torch.diag(torch.tensor(lams,dtype=torch.float64))
        for f in range(5):
            tr=torch.as_tensor(FOLDS!=f); A=Xs[:,tr]; W=torch.linalg.solve(A.transpose(1,2)@A+Lm,A.transpose(1,2)@Yt[:,tr])
            E[s][~tr.numpy()]=(Xs[:,~tr]@W).permute(1,0,2).reshape(-1,U*nbv).numpy()
        if base is not None: E[s]+=base[s]
    return E
if __name__=='__main__':
    acc={}; fs='b5'
    for m,s in BLOCKS:
        for rep in (1,3):
            t0=time.time(); out={}; keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep)
            Z=getZ(m,fs); tr=[Z[k] for k in range(4)]; tr[s]=np.delete(Z[s],rep,1); x=Z[s][:,rep]; nat=pred(m,f'{fs}_stack_cf')
            def go(nm,E): out[nm]=base_ll(x,templates(tr,s,E,NB[fs]))
            go('nat',nat)
            go('L30',restack(m,Z,5,keep,lam=30.)); go('L10',restack(m,Z,5,keep,lam=10.))
            pass
            if len(sys.argv)>1:
                go('pc40',restack(m,Z,5,keep,lam=30.,npc=40,lam_pc=30.)); go('pc40b',restack(m,Z,5,keep,lam=30.,npc=40,lam_pc=30.,both=True))
                go('pc150',restack(m,Z,5,keep,lam=30.,npc=150,lam_pc=100.))
            for k,v_ in out.items(): r=met_fold(v_); acc.setdefault(k,[]).append(r)
            print(m,s+1,rep,' '.join(f"{k} {acc[k][-1]['top1']:.4f}/{acc[k][-1]['nll']:.3f}" for k in out),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
