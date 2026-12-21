import numpy as np
t=np.arange(2748)
for a,b,nm in (("/home/user/work/exp_t2/proxy_mice1_s4.npz","/home/user/work/exp_t2b/t2s_mice1_3_lf3.npz","mice1 s4"),("/home/user/work/exp_t2/proxy_mice2_s4.npz","/home/user/work/exp_t2b/proxy_mice2_s4.npz","mice2 s4")):
    A=np.load(a)["LL"].argmax(1); B=np.load(b)["LL"].argmax(1)
    print(nm,"round1 acc %.3f T2B acc %.3f agree %.3f both-right %.3f same-wrong %.3f | P(T2B right | agree) %.3f"%((A==t).mean(),(B==t).mean(),(A==B).mean(),((A==t)&(B==t)).mean(),((A==B)&(A!=t)).mean(),(B==t)[A==B].mean()))
