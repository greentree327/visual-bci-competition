# Task 3 for v5: pipeline LL (exp_t3c) + decoder ensemble score C (siclink-enc-dec-final), fixed weights from the repeat-3 proxy, MBR one-to-one decision.
import numpy as np, sys, glob, time
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
W={'mice1':(0.35,0.50),'mice2':(0.49,0.47)}   # (a on pipeline LL, w on decoder log-softmax); proxy cross-fit means
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy')
ar=np.arange(2748); t0=time.time()
if sys.argv[1]=='proxy':
    UP='/root/.claude/uploads/a37868db-8389-5428-b0c4-a9b673baded4/'
    for m in ('mice1','mice2'):
        C=np.load(glob.glob(UP+f'*-C_viewens_{m}.npy')[0],allow_pickle=False).astype(np.float32); a,w=W[m]
        for k,s in enumerate((0,3)):
            LL=np.load(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{m}_{s}_i-*_v6.npy')[0],allow_pickle=False).astype(np.float32)
            o0=DC.decide(LL,G,mode='mbr_hung',T=1.5,U=U)['assign']; o1=DC.decide(a*LL+w*C[k],G,mode='mbr_hung',T=1.0,U=U)['assign']
            print(m,'s',s+1,'v4 rule %.4f -> v5 rule %.4f'%((o0==ar).mean(),(o1==ar).mean()),f'{time.time()-t0:.0f}s',flush=True)
else:
    for m in ('mice1','mice2'):
        C=np.load(f'/home/user/work/exp_dec/dl/final/C_final_{m}.npy',allow_pickle=False); I=np.load(f'/home/user/work/exp_dec/dl/final/ids_final_{m}.npy',allow_pickle=False); a,w=W[m]
        for s in range(1,5):
            d=np.load(f'/home/user/work/exp_t3c/t3_{m}_{s}.npz'); assert np.array_equal(d['ids'],I[s-1]); c=C[s-1].astype(np.float32); assert np.isfinite(c).all()
            o=DC.decide(a*d['LL']+w*c,G,mode='mbr_hung',T=1.0,U=U); asg=o['assign']; assert len(set(asg.tolist()))==2748
            np.savez(f't3_{m}_{s}.npz',ids=d['ids'],assign=asg,maxp=o['maxp'].astype(np.float32))
            print(m,s,'changed vs v4 %.3f'%(asg!=d['assign']).mean(),'maxp %.4f (v4 %.4f)'%(o['maxp'].mean(),d['maxp'].mean()),'agree with decoder argmax %.3f'%(asg==c.argmax(1)).mean(),f'{time.time()-t0:.0f}s',flush=True)
