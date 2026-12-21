# wf2: fold-0 (550-way) comparison WITH EB of the cross-fitted repeat-3-blind CNN (fold-0 model r3_f0_s0) and the in-sample repeat-3-blind
# CNN of the same recipe/seed (r3_f-1_s0). Both blind to repeat 3 everywhere -> honest. EB statistics (hierarchical per-unit) estimated on
# fold-0 chars only (the cf prediction exists only there); priors used raw (CNN heads are slope-calibrated). usage: wf2.py mouse
from t3c import *
m=sys.argv[1]; K3=[np.array([0,1,2])]*4; rep=3; f0=np.flatnonzero(FOLDS==0)
d0=np.load(C3+'raw/r3_f0_s0.npz'); assert (d0['te']==f0).all(); Pin=load_raw('r3',-1)[m]; tot={}
for v in ('b5','w4'):
    Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); Pi=(Pin[1] if v=='b5' else Pin[0])[:,f0]; Pc=d0[f'te_{m}_{v}']
    tr=[Zd[k][f0][:,K3[k]] for k in range(4)]
    for s in range(4):
        y=T64(Zd[s][f0,rep])
        for nm,E in (('cf',Pc),('in',Pi),('avg',(Pc+Pi)/2)):
            for eb in ('prior','EBh'):
                tp=templates_h(tr,s,E,nbv,**HP)
                if eb=='prior': tp['T']=tp['e']; tp['Vp']=tp['Vp']*0
                r=met(base_ll(y,tp)); tot.setdefault((nm,eb),[]).append((r['top1'],r['top5'],r['nll']))
                print(m,v,s+1,nm,eb,fmt(r),flush=True)
for k,vv in tot.items(): print(m,'MEAN(8 view-sessions)',k,'top1 %.4f top5 %.4f nll %.3f'%tuple(np.mean(vv,0)),flush=True)
