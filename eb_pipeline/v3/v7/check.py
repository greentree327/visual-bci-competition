import numpy as np
a=np.load('out_t2.npz',allow_pickle=False); j=np.load('jobs_t2.npz',allow_pickle=False)
assert (a['sid']==j['sid']).all() and (a['crisp']==j['crisp']).all(); print('rows match; rendered',(~np.isnan(a['Eo'])).sum(),'of',len(j['maxp']),'gray',((a['Eo']-a['Ec'])>2).sum())
