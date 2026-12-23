import numpy as np
O='/home/user/data/official/'; UN={'mice1':134,'mice2':78}
# spike counts in 1-ms bins, uint8 [trial, unit, 250]; train rows sorted by character (row = 4*char+rep)
def load(m,s,kind='train'):
    f={'train':f'train/{m}/session{s}.npz','t3':f'test/task3/{m}/session{s}.npz','t2':f'test/task2/{m}/session5.npz','t1':f'test/task1/{m}/session{s}.npz'}[kind]
    d=np.load(O+f,allow_pickle=False); p=d['trial_ptr']; n=len(p)-1; tr=np.repeat(np.arange(n),np.diff(p)); x=np.zeros((n,UN[m],250),np.uint8)
    np.add.at(x,(tr,d['unit_index'],d['spike_samples']//30),1)
    if kind=='train': y=d['target']; o=np.argsort(y,kind='stable'); return x[o],y[o]
    return x,None
PRE=[0,1,2,3,5,8,12,18,26,38,55,80,120]; POST=[0,1,2,3,5,8,12,18,26,40]
def cum(x): c=np.zeros(x.shape[:2]+(251,),np.int16); np.cumsum(x,-1,out=c[...,1:],dtype=np.int16); return c
def pre(c,t): return np.concatenate([np.sqrt(c[...,t-a]-c[...,t-b]+.0).astype(np.float32) for a,b in zip(PRE[:-1],PRE[1:])],-1)
def post(c,t,L=99): return np.concatenate([np.sqrt(c[...,t+b]-c[...,t+a]+.0).astype(np.float32) for a,b in zip(POST[:-1],POST[1:]) if b<=L],-1)
