from t3b import *
def perdim(m,fs,kinds):   # (4,N,U*nb,len(kinds)) -> treat every dim as a 'unit' with 1 bin
    return np.stack([pred(m,f'{fs}_{k}_cf') for k in kinds],-1)
if __name__=='__main__':
    acc={}; fs='b5'
    for m,s in BLOCKS:
        P38=enc_predictors(m); P57=enc_predictors(m,('cnn','krr','krr0'))
        for rep in (1,3):
            t0=time.time(); out={}; keep=[np.arange(4)]*4; keep[s]=np.delete(np.arange(4),rep)
            Z=getZ(m,fs); x=Z[s][:,rep]; nat=pred(m,f'{fs}_stack_cf')
            out['nat']=view_ll(None,Z,5,s,keep,x,E=nat)
            out['L30']=view_ll(P38,Z,5,s,keep,x,lam=30.)
            out['L30_57']=view_ll(P57,Z,5,s,keep,x,lam=30.)
            for nm,kinds in (('S2',('cnn','krr')),('S3',('cnn','krr','krr0'))):
                Pd=perdim(m,fs,kinds); E=restack(Pd,Z.reshape(4,2748,4,-1),1,keep,lam=1.0); out[nm]=view_ll(None,Z,5,s,keep,x,E=E)
            for k,v_ in out.items(): r=met_fold(v_); acc.setdefault(k,[]).append(r)
            print(m,s+1,rep,' '.join(f"{k} {acc[k][-1]['top1']:.4f}/{acc[k][-1]['nll']:.3f}" for k in out),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
