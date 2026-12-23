# merge the Task-3, v9 and early-variant Task-2 jobs (Task-2 rows last = rendered first; early variant only where it differs in mice1). Compact: 8-bit log weights.
import numpy as np
J=[dict(np.load(f'jobs_{k}.npz')) for k in('t3','t2_early','t2_v9')]; e=J[1]; k=np.arange(len(e['sid']))<2748; J[1]={q:e[q][k] for q in e}; J[1]['sid']=np.array(['early_'+s for s in J[1]['sid']])
D={q:np.concatenate([j[q] for j in J]) for q in('sid','idx','w','crisp','maxp')}; w=D['w'].astype(np.float32); r=np.log(np.maximum(w/w[:,:1],1e-6)); q8=np.clip(np.round(-r/13.9*255),0,255).astype(np.uint8)
print(len(D['sid']),'rows',(D['maxp']<.4).sum(),'to optimise; weight error from packing %.4f'%np.abs(np.exp(-q8/255*13.9)*w[:,:1]-w).max()); np.savez_compressed('jobs9.npz',sid=D['sid'],idx=D['idx'],q8=q8,w0=w[:,0],crisp=D['crisp'],maxp=D['maxp'])
