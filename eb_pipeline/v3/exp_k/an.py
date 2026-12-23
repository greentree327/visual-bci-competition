import numpy as np,glob,sys
D=[np.load(f,allow_pickle=False) for f in sorted(glob.glob(sys.argv[1]+'/part*.npz'))]; c=lambda k,ax:np.concatenate([d[k] for d in D],ax); ex,e3,tr,cell=c('ex',1),c('e32',1),c('tr',1),c('cell',0); n=np.arange(len(cell)); P={}
P['crisp']=tr[0]; P['current: K32, gate 2 on top-32']=np.where(e3[1]-e3[0]>2,tr[1],tr[0])
for k,K in enumerate((32,96,192),1): P[f'K{K} always']=tr[k]
for k,K in enumerate((32,96,192),1):
    for g in (0,1): P[f'K{K}, gate {g} on top-192']=np.where(ex[k]-ex[0]>g,tr[k],tr[0])
P['best of all on top-192']=tr[ex.argmax(0),n]; ref=P['current: K32, gate 2 on top-32']
for k,v in P.items(): d=v-ref; print(f'{k:34s}',' '.join(f'{v[cell==i].mean():6.2f}' for i in range(5) if (cell==i).any()),f'| T3 vs current {d[cell<4].mean():+.2f} +- {d[cell<4].std()/max((cell<4).sum(),1)**.5:.2f}',f'| T2m2 {d[cell==4].mean():+.2f} +- {d[cell==4].std()/max((cell==4).sum(),1)**.5:.2f}')
