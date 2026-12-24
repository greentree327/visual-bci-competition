"""v18 posteriors. Task 3 = visual views with Task-1 noise (as v17) + order evidence from the BP read-out; Task 2 = order-aware posterior. usage: blend18.py"""
import numpy as np,sys; sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC; from scipy.optimize import linear_sum_assignment
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=DC.build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100); N=2748; num=lambda s:np.array([int(str(x).split('pic')[-1]) for x in s]); c=lambda L:L.astype(np.float32)-L.astype(np.float32).max(1,keepdims=True)
W={'mice1':(.41,.24,.39),'mice2':(.47,.20,.35)}; WE={'mice1':.86,'mice2':.64}; O='/home/user/work/'; f=lambda S:(lambda P:P/P.sum(1,keepdims=True))(np.asarray(DC.sinkhorn_posterior(S.astype(np.float32),T=1.0)).astype(np.float32))
def out(m,s,P):
    assert np.isfinite(P).all() and P.shape==(N,N); q=np.load(O+f'v14/real_{m}_{s}.npz'); r,k=linear_sum_assignment(-(P@U.T).astype(np.float64)); cr=np.empty(N,int); cr[r]=k; e=lambda a:(P*U[a]).sum(1).mean()
    print(m,s,'maxp %.3f (v15 %.3f) | top1 same as v15 %.3f, where v15 was sure (>.8) %.3f | expected OCF new %.2f, v15 answers %.2f'%(P.max(1).mean(),q['P'].max(1).mean(),(P.argmax(1)==q['P'].argmax(1)).mean(),(P.argmax(1)==q['P'].argmax(1))[q['P'].max(1)>.8].mean(),e(cr),e(q['crisp'])),flush=True); np.savez(f'real_{m}_{s}.npz',P=P,crisp=cr)
for m in('mice1','mice2'):
    P=np.load({'mice1':O+'swarm/b/t2real_mice1.npz','mice2':'t2_mice2_P.npz'}[m])['P'].astype(np.float32); out(m,5,f(np.log(P+1e-9)))
    H=np.load(O+f'exp_dec/dl/final/C_final_{m}.npy',allow_pickle=False); n=np.load(O+f'exp_nc/dl/N_real_{m}.npz',allow_pickle=False)
    for s in range(4):
        z=np.load(O+f'exp_gaze/T1C/{m}_{s}_real.npz'); ids=num(z['ids']); assert (num(n[f'T3_{s}_ids'])==ids).all() and (num(np.load(O+f'exp_t3c/t3_{m}_{s+1}.npz')['ids'])==ids).all(); w=W[m]
        E=np.load(f'/dev/shm/f_t3real_{m}_{s+1}.npz'); e=c(E['E']) if m=='mice1' else (c(E['E'])+c(E['Eb']))/2
        out(m,s+1,f(w[0]*c(z[('g1s' if m=='mice1' else 'none')+'_t1_s0.2'])+w[1]*c(H[s])+w[2]*c(n[f'T3_{s}_gaze'])+WE[m]*e))
