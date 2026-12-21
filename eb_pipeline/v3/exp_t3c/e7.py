# e7: pair-specific (position-aware) cross-session EB vs shared EB-h. honest hold-out-repeat-3, prior = 5 in-sample rep-3-blind CNNs + krr4. usage: e7.py mouse view s,s,..
from t3c import *
import p2util
m=sys.argv[1]; v=sys.argv[2]; ss=[int(a) for a in sys.argv[3].split(',')]; rep=3; K3=[np.array([0,1,2])]*4
Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); tr=[Zd[k][:,K3[k]] for k in range(4)]
cnn=cnn_mean([p2util.rawtag(t) for t in p2util.M5])[m]; E=prior(m,v,K3,cnn,krr_cf(m,v,K3,'r3'))
for s in ss:
    y=T64(Zd[s][:,rep])
    print(m,s+1,v,'EB-h (templates_h)      ',fmt(met(base_ll(y,templates_h(tr,s,E,nbv,**HP)))),flush=True)
    print(m,s+1,v,'pair=False (same model)  ',fmt(met(base_ll(y,templates_pair(tr,s,E,nbv,pair=False)))),flush=True)
    print(m,s+1,v,'pair-specific c_kl       ',fmt(met(base_ll(y,templates_pair(tr,s,E,nbv,pair=True,verbose=True)))),flush=True)
    print(m,s+1,v,'pair-specific c_kl^0.5   ',fmt(met(base_ll(y,templates_pair(tr,s,E,nbv,pair=True,cpow=0.5)))),flush=True)
