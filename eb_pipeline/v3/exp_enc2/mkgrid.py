# raw (no TTA) prediction grid of ALL 2748 train glyphs at integer shifts -R..R, selected readouts. usage: mkgrid.py OUT.npz R model.pt [...]
from predict import *
from common import *
out=sys.argv[1]; R=int(sys.argv[2]); nets=load_models(*sys.argv[3:]); X=torch.tensor(IMG)[:,None]
G={(m,h):np.zeros((2*R+1,2*R+1,5,2748,MICE[m]*NB[h]),np.float16) for m in MICE for h in HEADS}
import time; t=time.time()
for dy in range(-R,R+1):
    for dx in range(-R,R+1):
        acc=0
        for net in nets:
            with torch.no_grad():
                for i in range(0,2748,256):
                    xb=shift(X[i:i+256],dy,dx); f=None
                    v=torch.cat([net(xb),net(xb,shared=True)],1)/len(nets)
                    for k,p in split(v).items(): G[k][dy+R,dx+R,:,i:i+256]+=p.numpy().transpose(1,0,2).astype(np.float16)
    print(dy,'%.0fs'%(time.time()-t),flush=True)
np.savez(out,R=R,**{f'{m}_{h}':v for (m,h),v in G.items()})
