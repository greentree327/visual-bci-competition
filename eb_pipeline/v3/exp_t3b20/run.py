# Task-3 proxy (repeat 4 of sessions 1 and 4 held out): 21-ms view (b10 edges, offset .375), same recipe as the six views of exp_t3c/p2.py. usage: run.py MOUSE
import sys,os; sys.path[:0]=['/home/user/work/exp_t3c','/home/user/work/exp_t3b']; m=sys.argv[1]
from t3c import *
VIEWS['b10']=([8,12,16,20,25,29,33,37,42,46,50],0.375); K3=[np.array([0,1,2])]*4; rep=3; t=time.time(); v='b10'; torch.set_num_threads(2)
def raw3(tag,seed): d=np.load(f'/home/user/work/exp_enc3/raw/{tag}_s{seed}.npz'); return {mm:(d[f'{mm}_w4_in'],d[f'{mm}_b5_in']) for mm in MICE}
mods=[load_raw('r3',-1,0),load_raw('r3e60',-1,1),load_raw('r3',-1,2),raw3('rep3_a48',0),raw3('rep3_b64',0)]; Z,mu,sd=view_Z(m,v); print(m,'Z',Z.shape,f'{time.time()-t:.0f}s',flush=True)
Kcf=krr_cf(m,v,K3,'r3'); print(m,'krr',f'{time.time()-t:.0f}s',flush=True); E=prior(m,v,K3,cnn_mean(mods)[m],Kcf); print(m,'prior',f'{time.time()-t:.0f}s',flush=True)
for s in (0,3):
    LL=block_ll(m,s,K3,Z[s][:,rep].reshape(2748,-1),E,v); print(m,s+1,v,fmt(met(LL)),f'{time.time()-t:.0f}s',flush=True); np.save(f'LL_{m}_{s}.npy',LL.numpy().astype(np.float32))
