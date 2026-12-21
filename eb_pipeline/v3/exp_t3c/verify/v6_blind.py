# verifier: independent repeat-blindness signature. c_r = <(P - mean_chars P) * (Z_r - mean of other repeats)> over sessions/chars/dims (x1e3)
# all-repeat in-sample model -> all four ~0 ; repeat-3-blind in-sample -> c0..2 > 0, c3 = -3*c0 ; char-cross-fitted -> all ~0
import sys,numpy as np
sys.path.insert(0,'/home/user/work/exp_t3c')
from t3c import *
import p2util
torch.set_num_threads(1)
for m in MICE:
    S={t:p2util.rawtag(t)[m] for t in p2util.M5}
    g=np.load(f'/home/user/work/exp_gpu/rep3blind_{m}.npz'); S['gpu rep3blind']=(g['w4_in'],g['b5_in'])
    g=np.load(f'/home/user/work/exp_gpu/in_{m}.npz'); S['gpu in_ (all reps; control)']=(g['w4_in'],g['b5_in'])
    g=np.load(f'/home/user/work/exp_t3c/gcf_{m}.npz'); S['gcf (delivered cf prior)']=(g['w4_own'].astype(np.float32),g['b5_own'].astype(np.float32))
    for vi,v in enumerate(('w4','b5')):
        Z=view_Z(m,v)[0].reshape(4,2748,4,-1)
        for k,P in S.items():
            P=P[vi]; Pc=P-P.mean(1,keepdims=True); o=[]
            for r in range(4):
                oth=[q for q in range(4) if q!=r]; o.append(1e3*float((Pc*(Z[:,:,r]-Z[:,:,oth].mean(2))).mean()))
            # per-session c_3
            c3s=[1e3*float((Pc[s]*(Z[s,:,3]-Z[s,:,:3].mean(1))).mean()) for s in range(4)]
            print(m,v,f'{k:28s} c_r:',' '.join(f'{x:+.2f}' for x in o),'| c_3 per session',' '.join(f'{x:+.2f}' for x in c3s),flush=True)
