# Task 2 blend: gaze-scored pipeline (b5+w4+21 ms) + decoder(s) [+ NeuroCLIP]; paired against the no-gaze blend. usage: c2.py MOUSE
import sys,glob; m=sys.argv[1]; exec(open('/home/user/work/exp_syn/comb.py').read().split("v7=None")[0]); torch.set_num_threads(2)
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy'); I=np.arange(2748)
R=c0(torch.tensor(np.load(f'/home/user/work/exp_syn/dl/H_real_{m}.npy',allow_pickle=False).astype(np.float32))); z=np.load(f'/home/user/work/exp_gaze/P_{m}_3.npz'); D=[H]+([R] if m=='mice1' else [])
g={k:c0(torch.tensor(z[k].astype(np.float32))) for k in z.files if k!='ids'}; A={'current':[P,B]+D}; A.update({k:[v]+D for k,v in g.items()})
nc=sorted(glob.glob(f'/home/user/work/exp_nc/dl/NC_{m}_*.npz'))
if nc:
    cat=lambda key,arm:c0(sum(torch.tensor(np.load(f)[key].astype(np.float32)) for f in nc if arm in f))
    for key in('tta','gaze'):
        for arm in('anscombe','pow75'):
            N_=cat(key,arm); C,w=cf([N_]); print(m,'network alone',arm,key,f'1-1 {hits(C).mean():.4f}',flush=True)
        N_=cat(key,'NC_'); A['current + net '+key]=[P,B]+D+[N_]; A['g1.5s + net '+key]=[g['g1.5s']]+D+[N_]; A['g1.5 + net '+key]=[g['g1.5']]+D+[N_]
b=None
for k,ms in A.items():
    C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
    print(m,f'{k:22s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],flush=True)
