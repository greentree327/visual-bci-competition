"""Task 3 of v17: pipeline with Task-1 noise + decoder C + contrastive network(s) + order terms -> real_{m}_{s}.npz. env NETS='dir:mode_weight,...' (default: old network only)"""
import sys,os,numpy as np,torch; sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC; from decide import build_utility; from scipy.optimize import linear_sum_assignment
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100); N=2748; num=lambda s:np.array([int(str(x).split('pic')[-1]) for x in s]); c=lambda L:L.astype(np.float32)-L.astype(np.float32).max(1,keepdims=True)
W={'mice1':(.41,.24,.39),'mice2':(.47,.20,.35)}; W3={'mice1':(1.05,.86),'mice2':(1.03,.86)}; NETS=[x.split(':') for x in os.environ.get('NETS','/home/user/work/exp_nc/dl:1').split(',')]; tot=[]
for m in('mice1','mice2'):
    H=np.load(f'/home/user/work/exp_dec/dl/final/C_final_{m}.npy',allow_pickle=False); NN=[(np.load(f'{d}/N_real_{m}.npz',allow_pickle=False),float(q)) for d,q in NETS]
    for s in range(4):
        z=np.load(f'/home/user/work/exp_gaze/T1C/{m}_{s}_real.npz'); ids=num(z['ids']); assert all((num(n[f'T3_{s}_ids'])==ids).all() for n,_ in NN) and (num(np.load(f'/home/user/work/exp_t3c/t3_{m}_{s+1}.npz')['ids'])==ids).all(); o=np.load(f't3ord_{m}_{s+1}.npz'); w=W[m]; g=W3[m]
        S=w[0]*c(z[('g1s' if m=='mice1' else 'none')+'_t1_s0.2'])+w[1]*c(H[s])+w[2]*sum(q*c(n[f'T3_{s}_gaze']) for n,q in NN)+g[0]*c(o['A'])+g[1]*c(o['B']); assert np.isfinite(S).all(); P=np.asarray(DC.sinkhorn_posterior(S,T=1.0)).astype(np.float32); P/=P.sum(1,keepdims=True); r,k=linear_sum_assignment(-(P@U.T).astype(np.float64)); cr=np.empty(N,int); cr[r]=k
        q=np.load(f'/home/user/work/v14/real_{m}_{s+1}.npz'); e=lambda a:(P*U[a]).sum(1).mean(); a=(cr!=q['crisp']).mean(); tot.append(e(cr)-e(q['crisp'])); print(m,s+1,'maxp %.3f (v14 %.3f) changed %.3f expected OCF new %.2f, v14 answers %.2f'%(P.max(1).mean(),q['P'].max(1).mean(),a,e(cr),e(q['crisp'])),flush=True); np.savez(f'real_{m}_{s+1}.npz',P=P,crisp=cr)
print('mean gain by its own belief %.2f'%np.mean(tot))
