# Task 3 blend: gaze-scored pipeline + decoder, weights cross-fitted; paired against the no-gaze blend. usage: c3.py mouse:session ...
import sys,glob; A_=sys.argv[1:]; src=open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]; exec(src); torch.set_num_threads(2)
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy'); I=np.arange(2748)
for q in A_:
    m,s=q.split(':'); s=int(s); z=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz'); H_=torch.tensor(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[{0:0,3:1}[s]].astype(np.float32)); b=None
    for k in z.files:
        C,w=cf([c0(torch.tensor(z[k].astype(np.float32))),H_]); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
        print(m,f's{s+1}',f'{k:6s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],flush=True)
