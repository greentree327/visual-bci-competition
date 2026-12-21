# wf: within-fold-0 comparison of a CROSS-FITTED repeat-3-blind CNN (fold-0 model, never saw fold-0 chars) and the IN-SAMPLE repeat-3-blind CNN
# rows = held-out repeat-3 trials of fold-0 chars, candidates = fold-0 chars (550-way). Prior-only templates (per-dim slope calibrated on the
# kept-repeat means of fold-0 chars... no EB) and with EB. usage: wf.py mouse
from t3c import *
m=sys.argv[1]; K3=[np.array([0,1,2])]*4; rep=3; f0=np.flatnonzero(FOLDS==0)
d0=np.load(C3+'raw/r3_f0_s0.npz'); assert (d0['te']==f0).all(); Pin=load_raw('r3',-1)[m]
for v in ('b5','w4'):
    Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); Kcf=krr_cf(m,v,K3,'r3')
    Pcf=np.zeros_like(Pin[1] if v=='b5' else Pin[0]); Pcf[:,f0]=d0[f'te_{m}_{v}']; Pi=Pin[1] if v=='b5' else Pin[0]
    for s in range(4):
        y=T64(Zd[s][:,rep]); tr=[Zd[k][:,K3[k]] for k in range(4)]; o=[]
        for nm,P in (('cf',Pcf),('in',Pi)):
            mse=float(((Zd[s][f0,rep]-P[s][f0])**2).mean())-1
            # raw prediction as prior (CNNs are slope-calibrated, e6), EB statistics from fold-0 chars only would be noisy -> use the raw prior for all chars
            # (cf prediction is only valid on fold 0, so templates are only evaluated there): prior-only LL with the session noise covariance
            Ss=ncov([T64(tr[s])]); dS=torch.diag(torch.diag(Ss)); LL=gauss_ll(y[f0],T64(P[s][f0]),0.5*Ss+0.6*dS)
            r=met(LL); o.append(f'{nm}: mse-1 {mse:+.4f} top1 {r["top1"]:.4f} top5 {r["top5"]:.4f} nll {r["nll"]:.3f}')
        print(m,v,s+1,' | '.join(o),flush=True)
