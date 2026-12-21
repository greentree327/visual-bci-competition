# keys / shapes / dtype / finite / non-zero of every deliverable (member by member, low memory)
import numpy as np, sys
G='/home/user/work/exp_gpu/'; U={'mice1':134,'mice2':78}; NB={'b5':5,'w4':4}
bad=0
def chk(name,a,shape=None,allow_zero=False):
    global bad
    fin=bool(np.isfinite(a).all()) if a.dtype.kind=='f' else True
    ok=fin and (shape is None or tuple(a.shape)==tuple(shape)) and (allow_zero or a.dtype.kind!='f' or float(np.abs(a.astype(np.float32)).max())>0)
    if not ok: bad+=1
    print(('OK  ' if ok else 'BAD ')+f'{name} {a.dtype} {a.shape} finite={fin}'+(f' absmax={float(np.abs(a.astype(np.float32)).max()):.3f} sd={float(a.astype(np.float32).std()):.3f}' if a.dtype.kind=='f' and a.size>50 else f' {a.tolist() if a.size<=12 else ""}'),flush=True)
for f in sys.argv[1:] or ['pred','in','rep3blind','in_seeds','s5','s5in','s4blind']:
    for m,nu in U.items():
        d=np.load(G+f'{f}_{m}.npz'); print('==',f,m,sorted(d.files))
        for k in d.files:
            a=d[k]; shape=None; fs=next((h for h in NB if (k.startswith(h+'_') or k.startswith('s5_'+h+'_'))),None)
            if fs:
                D=nu*NB[fs]; r=k.split(fs+'_',1)[1]
                if r=='shift': shape=(7,7,5,2748,D)
                elif r in('fit','zero'): shape=(5,2748,D)
                elif r in('own','in','in_a48','in_b64','cnn2_cf','cnn2_cf_a48','cnn2_cf_b64','stack2_cf'): shape=(4,2748,D)
                elif r in('cand','candT1','cnn2_cand','cnn2_candT1','stack2_cand'): shape=(4,340,D)
                elif r=='in_seeds': shape=(20,4,2748,D)
            if f=='s4blind' and fs and k.endswith(('shift','zero')):
                z=a[...,3,:,:] if k.endswith('shift') else a[3]; print('   readout3 absmax',float(np.abs(z.astype(np.float32)).max()))
                sh=a[...,4,:,:] if k.endswith('shift') else a[4]; mn=(a[...,:3,:,:] if k.endswith('shift') else a[:3]).astype(np.float32).mean(-3)
                print('   |shared - mean(readouts 1-3)| max',float(np.abs(sh.astype(np.float32)-mn).max()))
            chk(k,a,shape); del a
print('TOTAL BAD',bad)
