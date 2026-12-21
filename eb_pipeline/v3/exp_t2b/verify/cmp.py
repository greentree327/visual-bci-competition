import numpy as np, sys
sys.path.insert(0, "/home/user/work/exp_t3")
from decide import sinkhorn_posterior
V="/home/user/work/exp_t2b/verify/"
def sk(LL,T): return sinkhorn_posterior(LL.astype(np.float64),T,iters=60).argmax(1)
for m,T,files in (("mice2",1.5,["real_mice2_perm.npz","real_mice2_noperm.npz"]),("mice1",2.0,["real_mice1_perm.npz","real_mice1_initonly.npz","real_mice1_initonly_noperm.npz"])):
    z=np.load(f"/home/user/work/exp_t2b/t2_{m}.npz"); d={"delivered":(z["LL_init"],z["LL"])}
    for f in files:
        try: q=np.load(V+f); d[f]=(q["LL0"],q["LL"])
        except Exception as e: print("missing",f)
    ks=list(d); A={k:(d[k][0].argmax(1),d[k][1].argmax(1),sk(d[k][1],T)) for k in ks}
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            a,b=ks[i],ks[j]; print(m,a,"vs",b,"| init argmax agree %.4f | final argmax agree %.4f | final sk-argmax agree %.4f | max|dLL0| %.2e max|dLL| %.2e"%((A[a][0]==A[b][0]).mean(),(A[a][1]==A[b][1]).mean(),(A[a][2]==A[b][2]).mean(),np.abs(d[a][0]-d[b][0]).max(),np.abs(d[a][1]-d[b][1]).max()))
