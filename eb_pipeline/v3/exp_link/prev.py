"""Does the PREVIOUS character change the response to the next one? pred = B . (mean response of the previous character in the OTHER sessions). B learned on real links of three recordings, tested on the fourth.
Reported: expected log-LR gain per true link (w-weighted), and evidence for the left-out order when the term is added to the 0-40 ms links."""
import numpy as np,torch,sys; from data import *; torch.set_num_threads(4); torch.set_flush_denormal(True); N=2748; n=4*N; T=lambda q:torch.tensor(np.asarray(q,np.float32)); WY=((0,20),(20,40),(40,60),(60,80),(80,110),(110,150),(150,200),(200,250))
for m in('mice1','mice2'):
    OL={s:np.load(f'ol_{m}_{s}.npz') for s in(1,2,3,4)}; Y={};MR={}
    for s in OL:
        c=cum(load(m,s)[0]); U=c.shape[1]; f=lambda a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32).reshape(N,4,U)
        Y[s]=[]
        for a,b in WY: x=f(a,b); e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U)); Y[s].append((e-e.mean(0))/(e.std(0)+1e-3))
        z=np.concatenate([f(40,130).mean(1),f(130,250).mean(1)],1); MR[s]=(z-z.mean(0))/(z.std(0)+1e-3)
    tot={}
    for s in OL:
        def feat(q): z=T(sum(MR[x] for x in OL if x not in(q,))/3); return z
        tr=[x for x in OL if x!=s]; base=T(sum(MR[x] for x in OL)/4); u,sv,vt=torch.linalg.svd(base,full_matrices=False); V=vt[:40].T; ft={q:(lambda z:(z-z.mean(0))/z.std(0))(feat(q)@V) for q in OL}
        for wi,(a,b) in enumerate(WY):
            G=C=0;W=0
            for q in tr: i,j,w=(torch.tensor(OL[q][x]) for x in('i','j','w')); X=ft[q][i//4]; C=C+(X*w[:,None]).T@Y[q][wi][j]; W=W+(w*w).sum()
            Bh=C/W; se=1/W**.5; i,j,w=(torch.tensor(OL[s][x]) for x in('i','j','w')); y=Y[s][wi]
            S=y.T@y/n; S=.7*S+.3*torch.eye(U); iS=torch.linalg.inv(S); best=None
            for sh in(.05,.1,.2,.4,.8):
                p=(ft[s]@Bh)*sh; Z=(p@iS)@y.T-.5*((p@iS)*p).sum(1)[:,None]; g=(w*Z[i//4,j]).sum()/(w*w).sum(); bg=(torch.logsumexp(Z,0)-np.log(N)).mean(); v=(g-bg*w.sum()/(w*w).sum()*0-bg).item()
                pm=torch.randperm(n,generator=torch.Generator().manual_seed(0)); c0=((w*Z[i//4,pm[j]]).sum()/(w*w).sum()-bg).item(); tot.setdefault((wi,sh),[]).append((v,c0))
    for wi,(a,b) in enumerate(WY): print(m,f'response window {a}-{b} ms: gain per true link (nats) by strength',{sh:round(np.mean([v[0] for v in tot[wi,sh]]),3) for sh in(.05,.1,.2,.4,.8)},'shuffled',{sh:round(np.mean([v[1] for v in tot[wi,sh]]),3) for sh in(.1,.4)},flush=True)
