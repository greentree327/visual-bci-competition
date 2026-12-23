# split the Task-2 render into v9 rows and the fingerprint variant (mice1 rows from the early_ jobs, mice2 rows shared)
import numpy as np
z=np.load('out_v9t2.npz',allow_pickle=False); s=np.array([str(x) for x in z['sid']]); e=np.char.startswith(s,'early_'); d={k:z[k] for k in('opt','Eo','Ec','crisp')}; mx=np.concatenate([np.load('jobs9_t2.npz')['maxp']]); todo=mx<.4; print('rendered',int((~np.isnan(d['Eo'])).sum()),'of',int(todo.sum())); assert (~np.isnan(d['Eo']))[todo].all()
v=~e; np.savez_compressed('r_t2_v9.npz',sid=s[v],**{k:q[v] for k,q in d.items()}); n=np.char.replace(s,'early_',''); m1=set(n[e]); k=e|(v&~np.isin(s,list(m1))); np.savez_compressed('r_t2_early.npz',sid=n[k],**{q:a[k] for q,a in d.items()}); print(v.sum(),k.sum())
