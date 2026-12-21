from c3 import *
M5=['r3_0','r3e60_1','r3_2','enc3:rep3_a48_0','enc3:rep3_b64_0']
def rawtag(t):
    nm,seed=t.rsplit('_',1)
    if nm.startswith('enc3:'):
        d=np.load(f'/home/user/work/exp_enc3/raw/{nm[5:]}_s{seed}.npz'); return {mm:(d[f'{mm}_w4_in'],d[f'{mm}_b5_in']) for mm in MICE}
    return load_raw(nm,-1,int(seed))
