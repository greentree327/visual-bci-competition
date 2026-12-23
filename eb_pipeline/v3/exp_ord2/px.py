# Task 3 blend with the repeat-blind contrastive networks. usage: c3n.py mouse:session ...
import sys; A_=sys.argv[1:]; sys.argv=["x"]
import glob; exec(open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]); torch.set_num_threads(2); sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy'); I=np.arange(2748)
for q in A_:
    m,s=q.split(':'); s=int(s); z=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz'); H_=torch.tensor(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[{0:0,3:1}[s]].astype(np.float32)); n=np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False); f=lambda a:c0(torch.tensor(a.astype(np.float32))); b=None; P0=f(z['none']); P1=f(z['g1s']) if m=='mice1' else P0; Nt,Ng=f(n[f'T3r3_{s}_tta']),f(n[f'T3r3_{s}_gaze'])
    C,w=cf([P1,H_,Ng]); P=DC.sinkhorn_posterior(C.numpy().astype(np.float32),T=1.0).astype(np.float32); P/=P.sum(1,keepdims=True); np.save(f'/home/user/work/exp_ord2/PR3_{m}_{s}.npy',P); print(m,s,'proxy true-character probability %.4f max %.4f'%(P[I,I].mean(),P.max(1).mean()),flush=True)
