"""Per-trial gaze (glyph position) and gain marginalisation in the Task-2 likelihood; held-out session 4, encoders that never saw it.
usage: HEAD=b5|b10 NT=2 python g1.py MOUSE
Check: with only the zero offset and no gain, the sum over trials with covariance C+4h equals the pipeline's 4-trial-mean score."""
import sys; sys.path.insert(0,"/home/user/work/exp_t2h"); from st2c import *
torch.set_num_threads(NT); m=sys.argv[1]; t=3; t0=time.time(); LG='/home/user/work/exp_gaze/log.md'; P2='/home/user/work/exp_t2c/'
files=[f'/home/user/work/exp_hb/dl/models/hb8_nos4_{c}_f-1_s{s}.pt' for c in('a48','b64') for s in(0,)]
d=load(m,t); mi=d['mi']; delta=np.load(P2+f'cache/prep_{m}_{t}_gpu_blind.npz')['delta']; enc=EncSet(files,False); ns=len(d['src'])
E=enc.common(mi,delta); own=enc.own(mi).astype(np.float64); h=hscale(m,d['src'],'b5').reshape(-1,5)
if HEAD=='b10': h=np.repeat(h,2,1)*.5
h=np.maximum(h,.005).reshape(-1)
res=d['Y']-own; tau2=np.maximum(np.mean([(res[a]*res[b]).mean(0) for a in range(ns) for b in range(ns) if a<b],0),0); G=tau2/(tau2+d['V'].mean(0)/(4*ns)); T0=E[:ns].mean(0)+G*res.mean(0); T0=T0-T0.mean(0)
R=3; grid=[(dx,dy) for dx in range(-R,R+1) for dy in range(-R,R+1)]; e0=enc.common(mi,delta,readouts=[None])[0]
D=[(lambda q:q-q.mean(0))(enc.common(mi,delta+np.array([a,b,0.]),readouts=[None])[0]-e0) for a,b in grid]
gv=np.mean([ (q**2).mean(0) for (a,b),q in zip(grid,D) if abs(a)+abs(b)==1],0); log(f'{m} {HEAD} setup {time.time()-t0:.0f}s; response change for 1 px / template variance {gv.sum()/T0.var(0).sum():.3f}',LG)
L=whitener(d['C'],4*h,1).float(); f=lambda a:torch.tensor(a,dtype=torch.float32); xt=f(d['xt'])@L; tr=np.asarray(d['truth']); del enc
base=torch.tensor(loglik(d['xt'].mean(1),T0,whitener(d['C'],h),center=False)).float(); arms=[(0.,sg,1.) for sg in (0.,.2,.35)]+[(s0,sg,tg) for s0 in (.7,1.5,2.5) for sg in (0.,.2) for tg in (1.,.65)]
T0w=f(T0)@L; Dw=[f(q)@L for q in D]; del D; tot={k:torch.zeros(2748,2748) for k in arms}
for r in range(4):
    x=xt[:,r]; acc={k:None for k in arms}
    for gi,(a,b) in enumerate(grid):
        if a*a+b*b>9.5: continue
        Tw=T0w+Dw[gi]; pn=(Tw**2).sum(1); yp=x@Tw.T
        for sg in (0.,.2,.35):
            if sg==.35 and (a or b): continue
            if sg==0: s=yp-.5*pn
            else: den=1+sg*sg*pn; s=yp-.5*pn+.5*sg*sg*(yp-pn)**2/den-.5*torch.log(den)
            for k in arms:
                if k[1]!=sg or (k[0]==0 and (a or b)): continue
                q=s/k[2]-(0. if k[0]==0 else (a*a+b*b)/(2*k[0]**2)); acc[k]=q if acc[k] is None else torch.logaddexp(acc[k],q)
    for k in arms: tot[k]+=acc[k]*k[2]
    print('repeat',r,f'{time.time()-t0:.0f}s',flush=True)
rows=np.arange(2748); b0=None; c=lambda q:q-q.max(1,keepdim=True)[0]
log(f'   check {m} {HEAD}: max |difference| to the pipeline score {float((c(tot[arms[0]])-c(base)).abs().max()):.4f}',LG)
for k in arms:
    LL=c(tot[k]).numpy(); bn=min(((lambda P:(-np.log(P[rows,tr]+1e-300).mean(),T,P.argmax(1)==tr))(sinkhorn(LL,T,it=20)) for T in (1.,1.4,1.9)),key=lambda z:z[0])
    if b0 is None: b0=bn[2]
    df=bn[2].astype(float)-b0; log(f'{m} {HEAD} gaze sd {k[0]:.1f} gain sd {k[1]:.2f} temp {k[2]:.2f} | nll {bn[0]:.4f} (T {bn[1]}) one-to-one {bn[2].mean():.4f} diff {df.mean():+.4f} +- {df.std()/2748**.5:.4f}',LG)
o=torch.argsort(torch.tensor(tr)); torch.save({k:c(tot[k])[o].half() for k in ((0.,0.,1.),(0.,.2,1.),(1.5,.2,1.),(1.5,.2,.65))},f'/home/user/work/exp_gaze/LL_{m}_{HEAD}.pt')
