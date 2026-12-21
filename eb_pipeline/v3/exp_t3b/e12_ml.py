from t3b import *
from own import *
if __name__=='__main__':
    acc={}; fs='b5'; ALL=[np.arange(4)]*4
    for m,s in BLOCKS:
        Z=getZ(m,fs)
        cnn=pred(m,f'{fs}_cnn_cf')[...,None]; krr=pred(m,f'{fs}_krr_cf')[...,None]; krr0=pred(m,f'{fs}_krr0_cf')[...,None]
        for rep in (1,3):
            t0=time.time(); out={}; keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep); x=Z[s][:,rep]; Zd=Z.reshape(4,2748,4,-1); K=own_krr(Z,keep)
            def go(nm,Pd,lam=1.0): out[nm]=view_ll(None,Z,5,s,keep,x,E=restack(Pd,Zd,1,keep,lam=lam))
            go('S3',np.concatenate([cnn,krr,krr0],-1))
            go('cnn+K4',np.concatenate([cnn,K],-1)); go('cnn+K4L10',np.concatenate([cnn,K],-1),10.)
            go('K4',K); out['K4_2748']=out['K4']; out['K1_2748']=view_ll(None,Z,5,s,keep,x,E=K[...,2]); go('cnn+K3',np.concatenate([cnn,K[...,:3]],-1)); go('cnn+K2',np.concatenate([cnn,K[...,[0,2]]],-1))
            if rep==3:
                Pd=np.concatenate([cnn,K],-1); A=torch.as_tensor(np.concatenate([Pd[s],np.ones((2748,Pd.shape[2],1),np.float32)],-1),dtype=torch.float64).permute(1,0,2)
                Y=torch.as_tensor(Z[s][:,keep[s]].mean(1),dtype=torch.float64).T[:,:,None]; W=torch.linalg.solve(A.transpose(1,2)@A+torch.eye(6,dtype=torch.float64),A.transpose(1,2)@Y)[:,:,0]
                print('   median weights cnn,K1500,K5000,K15000,K50000,icpt',np.round(W.median(0).values.numpy(),3),' mean',np.round(W.mean(0).numpy(),3))
            for k,v_ in out.items(): r=met(v_) if '2748' in k else met_fold(v_); acc.setdefault(k,[]).append(r)
            print(m,s+1,rep,' '.join(f"{k} {acc[k][-1]['top1']:.4f}/{acc[k][-1]['nll']:.3f}" for k in out),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
