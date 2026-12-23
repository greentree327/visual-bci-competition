# Task 3 blend with the repeat-blind contrastive networks. usage: c3n.py mouse:session ...
import sys; A_=sys.argv[1:]; sys.argv=["x"]
import glob; exec(open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]); torch.set_num_threads(2); sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy'); I=np.arange(2748)
for q in A_:
    m,s=q.split(':'); s=int(s); z=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz'); H_=torch.tensor(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[{0:0,3:1}[s]].astype(np.float32)); n=np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False); f=lambda a:c0(torch.tensor(a.astype(np.float32))); b=None; P0=f(z['none']); P1=f(z['g1s']) if m=='mice1' else P0; Nt,Ng=f(n[f'T3r3_{s}_tta']),f(n[f'T3r3_{s}_gaze'])
    for k,ms in {'current':[P0,H_],'pipe v9':[P1,H_],'+net':[P1,H_,Nt],'+netgaze':[P1,H_,Ng],'net alone':[Ng]}.items():
        C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
        print(m,f's{s+1}',f'{k:10s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,4) for x in w.tolist()],flush=True)
