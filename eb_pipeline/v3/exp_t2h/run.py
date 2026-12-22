"""Self-trained Task-2 view with the 21-ms (b10) head. usage: HEAD=b10 NT=2 python run.py MOUSE T(3 proxy|4 real) TAG(mse8|hb8|full)
Recipe = exp_t2c/final.run without the Gabor ridge; transform = the one the v5 pipeline found label-free (b5 view); model-error variance = leave-session-out."""
from st2c import *
P2='/home/user/work/exp_t2c/'; ST=dict(rounds=6,temp=2.0,lamB=3000.0,lamG=5e5,xfit=0)
m,t,tag=sys.argv[1],int(sys.argv[2]),sys.argv[3]; t0=time.time(); assert (tag=='full')==(t==4)
stem={'mse8':'mse8_nos4','hb8':'hb8_nos4','full':'full_full'}[tag]
files=[f'/home/user/work/exp_hb/dl/models/{stem}_{c}_f-1_s{s}.pt' for c,s in (('a48',0),('a48',1),('b64',0),('b64',1),('a48',2),('a48',3),('b64',2),('b64',3))]
d=load(m,t); mi=d['mi']; ns=len(d['src']); delta=np.load(P2+f"cache/prep_{m}_{t}_gpu_{'real' if t==4 else 'blind'}.npz")['delta']; E=0;own=0;B=None;lso=0
for i in range(0,8,4):
    enc=EncSet(files[i:i+4],False); assert list(enc.act)==list(d['src'])
    if B is None: B=np.concatenate([pooled(enc,mi,delta,j) for j in range(2)],2)
    E=E+enc.common(mi,delta)/2; own=own+enc.own(mi)/2; th=enc.th(mi)
    lso=lso+np.stack([enc.common(mi,th[j],readouts=[a for a in enc.act if a!=s]).mean(0) for j,s in enumerate(enc.act)])/2; del enc
cen=lambda a:a-a.mean(0)
# model-error variance: v5's cross-fitted b5 estimate, moved to b10 by the unit's signal-variance ratio (in-sample residuals floor at 0, see old/)
def sv(v):
    Z=load_train(m,v)[0]; return np.stack([Z[k].mean(1).var(0)-Z[k].var(1,ddof=1).mean(0)/4 for k in d['src']]).mean(0).reshape(-1,NBH[v])
h5=hscale(m,d['src'],'b5').reshape(-1,5); s5=np.maximum(sv('b5').mean(1),0.01); s10=np.maximum(sv('b10').mean(1),0.0025)
h=np.maximum(np.repeat(h5,2,1)*np.minimum(s10/s5,1)[:,None],0.005).reshape(-1); assert HEAD=='b10'
log(f"[{m} t{t} {tag}] h5 mean {h5.mean():.3f} h10 mean {h.mean():.3f} ratio {np.median(s10/s5):.3f}")
g=np.load(P2+f'cache/g2_{m}_{t}.npz')['G2'].astype(np.float64); Es,Et=own.astype(np.float64),E[:ns].mean(0).astype(np.float64); res=d['Y']-Es
tau2=np.maximum(np.mean([(res[a]*res[b]).mean(0) for a in range(ns) for b in range(ns) if a<b],0),0); sig=d['V'].mean(0)/(4*ns); G=tau2/(tau2+sig); T0=Et+G*res.mean(0)
LL0=loglik(d['xt'].mean(1),T0,whitener(d['C'],h)); LL,_,hist=(LL0,0,[]) if os.environ.get('NOST') else self_train2(d,T0,h,B=B,G=g,truth=d['truth'],verbose=0,**ST)
if d['truth'] is not None: log(f"[{m} t{t} {tag} {HEAD}] h {h.mean():.3f} init {fmt(metrics(LL0,d['truth'],Ts=(1.5,)))} | final {fmt(metrics(LL,d['truth'],Ts=(1.5,)))} | {np.round(hist,4).tolist()} {time.time()-t0:.0f}s")
else: log(f"[{m} t{t} {tag} {HEAD}] h {h.mean():.3f} init==final {(LL0.argmax(1)==LL.argmax(1)).mean():.3f} {time.time()-t0:.0f}s")
np.savez(D_+f'LL_{m}_{t}_{tag}_{HEAD}.npz',LL=LL.astype(np.float32),LL0=LL0.astype(np.float32),truth=d['truth'] if t<4 else np.zeros(0),ids=d['ids'] if t==4 else np.zeros(0),delta=delta)
