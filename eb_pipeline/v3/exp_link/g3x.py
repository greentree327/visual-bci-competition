import numpy as np
def rep(q):
    d=np.diag(q); rk=(q>d).sum(0); best=(-9,0)
    for t in(.15,.2,.25,.3,.35,.4,.5,.6,.7,.8,1.): z=q*t; mx=z.max(0); best=max(best,((np.log(len(z))+(d*t-mx-np.log(np.exp(z-mx).sum(0)))).mean(),t))
    return best[0],(rk==0).mean(),np.median(rk),best[1]

