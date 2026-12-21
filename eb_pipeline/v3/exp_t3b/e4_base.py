from lib import *
def run(m,s,rep,fs,kind='stack',**kw):
    Z=getZ(m,fs); E=pred(m,f'{fs}_{kind}_cf'); tr=[Z[k] for k in range(4)]; tr[s]=np.delete(Z[s],rep,1)
    tp=templates(tr,s,E,NB[fs]); return tp,Z[s][:,rep]
if __name__=='__main__':
    acc={}
    for m,s in BLOCKS:
        for rep in (1,3):
            t=time.time(); L={}
            for fs in ('w4','b5'):
                tp,x=run(m,s,rep,fs); L[fs]=base_ll(x,tp)
                if rep==3 and fs=='b5': print('   tr A %.2f B %.2f Vp %.2f'%(torch.trace(tp['A']),torch.trace(tp['B']),torch.trace(tp['Vp'])))
            L['ens']=0.5*(L['w4']+L['b5'])
            for k,v in L.items():
                r=met_fold(v); acc.setdefault(k,[]).append(r); print(m,s+1,rep,k,fmt(r),f'{time.time()-t:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
