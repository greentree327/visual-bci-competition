import sys,glob; src=open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]; exec(src); torch.set_num_threads(2); sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; UU=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy'); I=np.arange(2748); ld=lambda f:torch.tensor(np.load(f,allow_pickle=False).astype(np.float32))
def ev(n,C): a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=UU)['assign']; print(n,'one-to-one %.4f OCF %.2f'%((a==I).mean(),UU[a,I].mean()),flush=True)
for mm in('mice1','mice2'):
    Z=np.load(f'/home/user/work/exp_prev/ceil_{mm}.npz')
    for s in(0,3):
        b=[c0(ld(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{mm}_{s}_i-*_v6.npy')[0])),ld(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{mm}.npy')[{0:0,3:1}[s]]]; k=lambda r:torch.tensor(Z[f'{s}_{r}'].astype(np.float32))
        ev(f'T3 {mm} s{s+1} base',cf(b)[0]); ev('   + predecessor known',cf(b+[k(0)])[0]); ev('   + predecessor and successor known',cf(b+[k(0),k(1)])[0])
