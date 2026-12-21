from t3b import *
from own import *
L6=((150,1500),(500,5000),(1500,15000),(5000,50000),(15000,150000),(50000,500000))
L3x=((1500,1500),(5000,5000),(500,50000))
if __name__=='__main__':
    acc={}; fs='b5'
    for m,s in BLOCKS:
        Z=getZ(m,fs); cnn=pred(m,f'{fs}_cnn_cf')[...,None]; krr=pred(m,f'{fs}_krr_cf')[...,None]; krr0=pred(m,f'{fs}_krr0_cf')[...,None]
        for rep in (3,):
            t0=time.time(); out={}; keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep); x=Z[s][:,rep]; Zd=Z.reshape(4,2748,4,-1); K=own_krr(Z,keep,L6+L3x)
            def go(nm,Pd,lam=1.0):
                L=view_ll(None,Z,5,s,keep,x,E=restack(Pd,Zd,1,keep,lam=lam)); out[nm]=L
                if 'cnn' not in nm: out[nm+'_2748']=L
            out['nat']=view_ll(None,Z,5,s,keep,x,E=pred(m,f'{fs}_stack_cf'))
            go('S3',np.concatenate([cnn,krr,krr0],-1))
            go('K1',K[...,4:5]); go('K4',K[...,2:6]); go('K6',K[...,:6]); go('K9',K); go('K3lo',K[...,:3])
            go('cnn+K4',np.concatenate([cnn,K[...,2:6]],-1)); go('cnn+K6',np.concatenate([cnn,K[...,:6]],-1)); go('cnn+K9',np.concatenate([cnn,K],-1)); go('cnn+K9L10',np.concatenate([cnn,K],-1),10.)
            go('cnn+S3+K9',np.concatenate([cnn,krr,krr0,K],-1))
            for k,v_ in out.items(): r=met(v_) if '2748' in k else met_fold(v_); acc.setdefault(k,[]).append(r)
            print(m,s+1,rep,' '.join(f"{k} {acc[k][-1]['top1']:.4f}/{acc[k][-1]['nll']:.3f}" for k in out),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
