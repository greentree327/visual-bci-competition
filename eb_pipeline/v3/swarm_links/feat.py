"""Per-trial features for real-boundary links. x = history side (trial i), y = response side (trial j). Group-of-4 residuals only use the group itself, so they work for unknown groups."""
from com import *
WI=((0,40),(40,80),(80,130),(130,180),(180,215),(215,240),(240,250)); WJ=((0,20),(20,40),(40,60),(60,80),(80,110),(110,150),(150,200),(200,250)); RAW=((0,8),(8,18),(18,26),(26,40))
def feats(m,s,kind='train'):
    c=cum(load(m,s,kind)[0]); U=UN[m]
    if (m,s)==('mice2',4): pass   # unit 56 handled below
    g=lambda W:np.stack([np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32) for a,z in W],1)   # trials, windows, units
    A,B,R=g(WI),g(WJ),g(RAW); loo=lambda x:(lambda y:(y-(y.sum(1,keepdims=True)-y)/3).reshape(x.shape))(x.reshape((N,4)+x.shape[1:])); gm=lambda x:x.reshape((N,4)+x.shape[1:]).mean(1)
    z=lambda x:(x-x.mean(0))/(x.std(0)+.05); o={'xr':z(loo(A)),'xm':z(gm(A)),'xraw':z(A),'yr':z(loo(B)),'yraw':z(R),'ym':z(gm(B))}
    if (m,s)==('mice2',4): 
        for k in o: o[k][:,:,56]=0
    return {k:v.astype(np.float32) for k,v in o.items()}
