import sys,numpy as np
sys.path.insert(0,'/home/user/work/exp_t3'); import torch; torch.set_num_threads(1)
import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=np.load('/home/user/work/exp_t3/U.npy').astype(np.float32)
r=np.load('res_mice1_1_1.npz'); R=r['R']
ak=DC.decide(np.load('LLk_mice1_1_1.npy'),G,mode='mbr_hung',T=1.5)['assign']; ar=DC.decide(np.load('LLr1_mice1_1_1.npy'),G,mode='mbr_hung',T=1.5)['assign']
print('same 250 rows: official k %.2f r1 %.2f | U-proxy k %.2f r1 %.2f | acc k %.3f r1 %.3f | acc all rows k %.3f r1 %.3f'%(r['t3b_k_mbr_hung'].mean(),r['t3r1_mbr_hung'].mean(),U[ak[R],R].mean(),U[ar[R],R].mean(),(ak[R]==R).mean(),(ar[R]==R).mean(),(ak==np.arange(2748)).mean(),(ar==np.arange(2748)).mean()))
w=ak[R]!=R; w2=ar[R]!=R
print('official on wrong rows: k %.2f (n=%d)  r1 %.2f (n=%d); corr official vs U on these rows %.3f'%(r['t3b_k_mbr_hung'][w].mean(),w.sum(),r['t3r1_mbr_hung'][w2].mean(),w2.sum(),np.corrcoef(np.r_[r['t3b_k_mbr_hung'],r['t3r1_mbr_hung']],np.r_[U[ak[R],R],U[ar[R],R]])[0,1]))
