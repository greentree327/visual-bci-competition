# held-out rows with known truth: 150 per Task-3 proxy block (repeat 4 of s1,s4; both mice; pipeline + decoder, cross-fitted weights) and 150 of the Task-2 proxy mice2 (v7 rule)
import sys,glob; src=open('/home/user/work/exp_hb/comb.py').read().split("m=sys.argv[1]")[0]; exec(src); torch.set_num_threads(4)
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy'); K=192; rng=np.random.default_rng(5); R={k:[] for k in('cell','true','idx','w','crisp')}
ld=lambda f:torch.tensor(np.load(f,allow_pickle=False).astype(np.float32))
def add(cell,C):
    S=C.numpy().astype(np.float64); P=DC.sinkhorn_posterior(S,1.0); P=P/P.sum(1,keepdims=True); a=DC.decide(S.astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; r=np.sort(rng.choice(2748,150,replace=False)); i=np.argsort(-P[r],1)[:,:K]; w=np.take_along_axis(P[r],i,1); cs=w.cumsum(1)
    print(cell,'crisp top1 %.3f'%(a==np.arange(2748)).mean(),'mass top32 %.3f top96 %.3f top192 %.3f'%tuple(cs[:,[31,95,191]].mean(0)),'truth within 32/96/192',[round(float((i[:,:k]==r[:,None]).any(1).mean()),3) for k in(32,96,192)],flush=True)
    for k,x in zip(R,(np.full(150,cell),r,i,w,a[r])): R[k].append(x)
for ci,(m,s) in enumerate((('mice1',0),('mice1',3),('mice2',0),('mice2',3))):
    P_=c0(ld(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{m}_{s}_i-*_v6.npy')[0])); H_=ld(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy')[{0:0,3:1}[s]]; add(ci,cf([P_,H_])[0])
m='mice2'; sys.argv=['x',m]; src2=open('/home/user/work/exp_syn/comb.py').read().split("v7=None")[0]; exec(src2); add(4,cf([P,B,H])[0])
np.savez_compressed('jobs.npz',cell=np.concatenate(R['cell']).astype(np.int8),true=np.concatenate(R['true']).astype(np.int16),idx=np.concatenate(R['idx']).astype(np.int16),w=np.concatenate(R['w']).astype(np.float16),crisp=np.concatenate(R['crisp']).astype(np.int16))
