# our held-out OCF per cell in the units their notes use (Task 2 proxy session 4, Task 3 proxy sessions 1 and 4), crisp one-to-one and MBR
import sys,glob; src=open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]; exec(src); torch.set_num_threads(4)
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy'); I=np.arange(2748)
ld=lambda f:torch.tensor(np.load(f,allow_pickle=False).astype(np.float32))
def ev(n,C):
    S=C.numpy().astype(np.float32); a=DC.decide(S,G,mode='mbr_hung',T=1.0,U=U)['assign']; print(n,'top1 %.4f OCF %.2f'%((a==I).mean(),U[a,I].mean()),flush=True)
for m in ('mice1','mice2'):
    for s in (0,3):
        P_=c0(ld(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{m}_{s}_i-*_v6.npy')[0])); H_=ld(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy')[{0:0,3:1}[s]]; ev(f'T3 {m} s{s+1}',cf([P_,H_])[0])
m='mice2'; sys.argv=['x',m]; exec(open('/home/user/work/exp_syn/comb.py').read().split("v7=None")[0]); ev('T2 mice2 s4',cf([P,B,H])[0])
m='mice1'; sys.argv=['x',m]; exec(open('/home/user/work/exp_syn/comb.py').read().split("v7=None")[0]); ev('T2 mice1 s4 (v7)',cf([P,B,H])[0])
