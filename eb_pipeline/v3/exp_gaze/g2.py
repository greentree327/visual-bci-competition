"""Full Task-2 pipeline (self-trained b5 and w4 views + 21-ms view) with a per-trial gaze offset shared by the views. usage: g2.py view MOUSE T (HEAD env) | g2.py score MOUSE T
T=3 proxy (session 4 unseen, encoders blind to it), T=4 real session 5. The view step saves whitened templates, whitened trials and the whitened template change for every offset."""
import sys,os,time; sys.path.insert(0,'/home/user/work/exp_t2h' if os.environ.get('HEAD')=='b10' else '/home/user/work/exp_t2c'); GZ='/home/user/work/exp_gaze/'; P2='/home/user/work/exp_t2c/'
mode,m,t=sys.argv[1],sys.argv[2],int(sys.argv[3]); grid=[(a,b) for a in range(-4,5) for b in range(-4,5) if a*a+b*b<=10.5]; t0=time.time()
if mode=='view':
    from st2c import *
    h1=HEAD; blind=t==3; EB='/home/user/work/exp_gpu/dl/siclink-enc-'; HB='/home/user/work/exp_hb/dl/models/'; ORD=(('a48',0),('a48',1),('b64',0),('b64',1),('a48',2),('a48',3),('b64',2),('b64',3))+(() if blind or h1=='b10' else (('a48',4),('a48',5),('b64',4),('b64',5)))
    files=[(HB+('hb8_nos4_' if blind else 'full_full_') if h1=='b10' else EB+('blind/models/nos4_' if blind else 'all/models/all_'))+f'{c}_f-1_s{s}.pt' for c,s in ORD]
    d=load(m,t); mi=d['mi']; ns=len(d['src']); pc=f"{P2}cache/prep_{m}_{t}_gpu_{'blind' if blind else 'real'}"; p=np.load(pc+('_w4' if h1=='w4' else '')+'.npz'); delta=p['delta']; g=np.load(P2+f'cache/g2_{m}_{t}.npz')
    if h1=='b10':
        E=own=0
        for i in range(0,8,4): enc=EncSet(files[i:i+4],False); E=E+enc.common(mi,delta)/2; own=own+enc.own(mi)/2; del enc
        def sv(v): Z=load_train(m,v)[0]; return np.stack([Z[k].mean(1).var(0)-Z[k].var(1,ddof=1).mean(0)/4 for k in d['src']]).mean(0).reshape(-1,NBH[v])
        h5=hscale(m,d['src'],'b5').reshape(-1,5); s5=np.maximum(sv('b5').mean(1),.01); s10=np.maximum(sv('b10').mean(1),.0025); h=np.maximum(np.repeat(h5,2,1)*np.minimum(s10/s5,1)[:,None],.005).reshape(-1)
    else: E,own,h=p['E'],p['own'],p['h']
    Es,Et=own.astype(np.float64),E[:ns].mean(0).astype(np.float64)
    if h1=='b5': Es=.8*Es+.2*g['ridge_src']; Et=.8*Et+.2*g['ridge_t']
    res=d['Y']-Es; tau2=np.maximum(np.mean([(res[a]*res[b]).mean(0) for a in range(ns) for b in range(ns) if a<b],0),0); G=tau2/(tau2+d['V'].mean(0)/(4*ns)); T0=Et+G*res.mean(0)
    if h1=='b10': Tt=T0-T0.mean(0)
    else: LL,Tts,_=self_train2(d,T0,h,B=p['B'][:,:,:96],G=g['G2'].astype(np.float64),truth=None,verbose=0,rounds=6,temp=2.,lamB=3000.,lamG=5e5); Tt=Tts[0]
    ref={'b5':f'proxy_{m}_s4_gpu.npz' if blind else f'realLL_{m}_gpu.npz','w4':f'proxy_{m}_s4_gpu_w4.npz' if blind else f'realLL_{m}_gpu_w4.npz'}
    L0=loglik(d['xt'].mean(1),Tt,whitener(d['C'],h),center=False); R=np.load(P2+ref[h1])['LL'] if h1!='b10' else np.load(f"/home/user/work/exp_t2h/LL_{m}_{t}_{'hb8' if blind else 'full'}_b10.npz")['LL0']; c=lambda L:L-L.max(1,keepdims=True)
    print(m,t,h1,'max |difference| to the stored pipeline scores %.4f, argmax agreement %.4f'%(np.abs(c(L0)-c(R)).max(),(L0.argmax(1)==R.argmax(1)).mean()),f'{time.time()-t0:.0f}s',flush=True)
    L=whitener(d['C'],4*h,1); enc=EncSet([files[0],files[2]],False); e0=enc.common(mi,delta,readouts=[None])[0]; D=np.stack([(lambda q:((q-q.mean(0))@L.numpy()).astype(np.float16))(enc.common(mi,delta+np.array([a,b,0.]),readouts=[None])[0]-e0) for a,b in grid])
    np.savez(GZ+f'w_{m}_{t}_{h1}.npz',T=(Tt@L.numpy()).astype(np.float32),x=(d['xt']@L.numpy()).astype(np.float32),D=D,truth=d['truth'] if blind else np.zeros(0),ids=d['ids'] if not blind else np.zeros(0)); print('saved',D.shape,f'{time.time()-t0:.0f}s',flush=True)
else:
    import numpy as np,torch; torch.set_num_threads(int(os.environ.get('NT','2'))); WV={'mice1':(.313,.313,.374),'mice2':(.351,.351,.298)}[m]   # v5 pipeline = mean of b5,w4; then the v7 ratio pipeline : 21-ms view
    V=[(lambda z:(torch.tensor(z['T']),torch.tensor(z['x']),z['D']))(np.load(GZ+f'w_{m}_{t}_{v}.npz')) for v in ('b5','w4','b10')]; z=np.load(GZ+f'w_{m}_{t}_b5.npz'); tr,ids=z['truth'],z['ids']; ARMS={'none':(0,0,1.),'gain':(0,.2,1.),'g1':(1.,.2,.65),'g1.5':(1.5,.2,1.),'g1.5s':(1.5,.2,.65),'g2.5':(2.5,.2,1.),'g2.5s':(2.5,.2,.65)}
    tot={k:torch.zeros(2748,2748) for k in ARMS}
    for r in range(4):
        acc={k:None for k in ARMS}
        for gi,(a,b) in enumerate(grid):
            s2=torch.zeros(2748,2748); s0=None if (a or b) else torch.zeros(2748,2748)
            for w,(T,x,D) in zip(WV,V):
                Tw=T+torch.tensor(D[gi].astype(np.float32)); pn=(Tw**2).sum(1); yp=x[:,r]@Tw.T; den=1+.04*pn; s2+=w*(yp-.5*pn+.02*(yp-pn)**2/den-.5*torch.log(den))
                if s0 is not None: s0+=w*(yp-.5*pn)
            for k,(sd,sg,tg) in ARMS.items():
                if sd==0:
                    if a or b: continue
                    acc[k]=s2 if sg else s0; continue
                q=s2/tg-(a*a+b*b)/(2*sd*sd); acc[k]=q if acc[k] is None else torch.logaddexp(acc[k],q)
        for k,(sd,sg,tg) in ARMS.items(): tot[k]+=acc[k]*tg
        print('repeat',r,f'{time.time()-t0:.0f}s',flush=True)
    o=np.argsort(tr) if t==3 else np.arange(2748); np.savez(GZ+f'P_{m}_{t}.npz',ids=ids,**{k:(lambda q:q-q.max(1,keepdim=True)[0])(v)[o].clamp(min=-200).numpy().astype(np.float16) for k,v in tot.items()}); print('done',f'{time.time()-t0:.0f}s')
