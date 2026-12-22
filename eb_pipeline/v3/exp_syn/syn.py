"""Contrastive spikes->glyph decoder with SYNTHETIC trials (Task-2 proxy: sessions 1-3 train, session 4 unseen).
synthetic trial of glyph c in session s = cross-fitted encoder template + EB residual of the OTHER train sessions + real residual of a random trial of another glyph + model-error noise.
Arms: real | syn50 | syn80 (share of synthetic rows) | syn50k (input = mean of 1-4 trials, tested on 4-trial means). usage: python syn.py main | worker WID NW"""
import os,sys,json,time,glob,subprocess; os.environ['SIC_HEADS']='b5'
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__))+'/'; sys.path.insert(0,HERE); import klib as K, dec as D
SMOKE=int(os.environ.get('SMOKE',0)); TMP=K.TMP; WK=K.WK; N=2748; MI={'mice1':0,'mice2':1}
GCFG=dict(enc='mlp',pdrop=.3,pin=.2,H=1024,L=2,E=256,sess=[0,1,2],aug=dict(gjit=1.0)); EP=1 if SMOKE else 16; STEP0=516
ARMS={'real':(0.,0),'syn50':(.5,0),'syn80':(.8,0),'syn50k':(.5,1)}; SEEDS=[0] if SMOKE else [0,1,2]
JOBS=[(a,m,s) for s in SEEDS for a in ARMS for m in MI]
def cen(a): return a-a.mean(0)
def templates(dev):
    """cross-fitted own-session templates [4,N,D] from the siclink-enc-cf models"""
    fs=sorted(glob.glob(os.environ.get('CFDIR','/kaggle/input')+'/**/cf_*_f*_s*.pt',recursive=True)); assert len(fs)==40,len(fs)
    if SMOKE: fs=[f for f in fs if 'a48' in f and f.endswith('_s0.pt')]
    X=torch.tensor(np.load(TMP+'img.npy'))[:,None].to(dev); FO=K.emb()['folds'].astype(int); out={m:np.zeros((4,N,n*5),np.float64) for m,n in K.MICE.items()}; cnt=np.zeros(N)
    for f in fs:
        d=torch.load(f,map_location='cpu',weights_only=False); net=K.Enc({'HEADS':['w4','b5'],**d['cfg']}).to(dev); net.load_state_dict(d['state']); net.eval(); ix=np.flatnonzero(FO==d['fold'])
        with torch.no_grad(): y=torch.cat([net.readout(K.corefeat(net,X[ix[i:i+128]])) for i in range(0,len(ix),128)]).permute(1,0,2,3).cpu().numpy()
        out['mice1'][:,ix]+=y[:,:,:134,4:9].reshape(4,len(ix),-1); out['mice2'][:,ix]+=y[:,:,134:,4:9].reshape(4,len(ix),-1); cnt[ix]+=1
    assert cnt.min()==cnt.max()==len(fs)//5
    for m in MI:
        E_=out[m]/cnt[None,:,None]; np.save(TMP+f'cf_{m}.npy',E_.astype(np.float32)); Z=np.load(TMP+f'Z_{m}_b5.npy'); print('template FEV',m,[round(K.fev(E_[s],Z[s],np.arange(N)),3) for s in range(4)],flush=True)
class Dat:
    def __init__(s,m,dev):
        Z=np.load(TMP+f'Z_{m}_b5.npy'); E_=np.load(TMP+f'cf_{m}.npy').astype(np.float64); s.dev=dev; s.nu=K.MICE[m]; Y=Z.mean(2).astype(np.float64); V=np.stack([Z[k].var(1,ddof=1).mean(0) for k in range(4)]); T=[]; h=[]
        for t in range(3):
            ks=[k for k in range(3) if k!=t]; r=np.stack([cen(Y[k]-E_[k]) for k in ks]); t2=np.maximum((r[0]*r[1]).mean(0),0); v=V[ks].mean(0)/8; T.append(cen(E_[t]+t2/(t2+v)*r.mean(0)))
            h.append(np.maximum((cen(Y[t]-T[-1])**2).mean(0)-V[t]/4,.005))
        s.X=torch.tensor(Z).to(dev); s.T=torch.tensor(np.stack(T)).float().to(dev); s.h=torch.tensor(np.stack(h)).float().to(dev).sqrt(); s.R=(s.X[:3]-s.X[:3].mean(2,keepdim=True))*(4/3)**.5
        print(m,'model-error var',[round(float(x.pow(2).mean()),4) for x in s.h],flush=True)
    def batch(s,si,ch,ps,mk):
        B=len(ch); d=s.dev; k=torch.where(torch.rand(B,1,1,device=d)<.5,1,2) if not mk else torch.randint(1,5,(B,1,1),device=d)      # trials averaged (mk=0: trial mixing p=.5, as in dec.py)
        keep=(torch.rand(B,4,1,device=d).argsort(1).argsort(1)<k).float(); real=s.X[si,ch]; j=torch.randint(N,(B,4),device=d); r=torch.randint(4,(B,4),device=d)
        syn=s.T[si,ch][:,None]+s.R[si,j,r]+(torch.randn(B,real.shape[-1],device=d)*s.h[si])[:,None]
        x=torch.where(torch.rand(B,1,1,device=d)<ps,syn,real); return (x*keep).sum(1)/keep.sum(1)
def train(arm,m,seed,dev):
    torch.manual_seed(1000+seed); np.random.seed(seed); ps,mk=ARMS[arm]; d=Dat(m,dev); img=torch.tensor(np.load(TMP+'img.npy')).float()[:,None].to(dev); spk=D.SpkEnc(d.nu,5,GCFG,3).to(dev); gly=D.GlyEnc(m,GCFG,3).to(dev); ls=nn.Parameter(torch.tensor(np.log(10.),dtype=torch.float32,device=dev))
    pn=[(n,p) for q in (spk,gly) for n,p in q.named_parameters() if n!='th']; dc=[p for n,p in pn if p.ndim>1]; lr=1e-3; gr=[dict(params=dc,weight_decay=.05),dict(params=[p for n,p in pn if p.ndim<=1]+[ls],weight_decay=0.),dict(params=[gly.th],weight_decay=0.,lr=3e-3)]
    ST=EP*3*(N*4//256) if not SMOKE else 6; opt=torch.optim.AdamW(gr,lr); sch=torch.optim.lr_scheduler.OneCycleLR(opt,[lr,lr,3e-3],total_steps=ST,pct_start=.15); amp=dev.type=='cuda'; t0=time.time(); tl=0
    for it in range(1,ST+1):
        si=int(torch.randint(3,(1,))); ch=torch.randint(N,(256,),device=dev); x=d.batch(si,ch,ps,mk).reshape(256,d.nu,5); x=x*(torch.rand(256,d.nu,1,device=dev)>.2); x=x+.3*torch.randn_like(x)
        cand=torch.unique(torch.cat([ch,torch.randperm(N,device=dev)[:1024]])); lab=torch.searchsorted(cand,ch)
        with torch.autocast('cuda',enabled=amp): fe,_=spk(x,si); ge,_=gly(img[cand],si,cand)
        l=F.cross_entropy(D.scores(fe.float(),ge.float(),ls),lab); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(dc,5.); opt.step(); sch.step(); tl+=l.item()
        with torch.no_grad(): ls.clamp_(0,np.log(100.))
        if it%(max(ST//4,1))==0: print(arm,m,seed,'step',it,'/',ST,'ce %.3f'%(tl/max(ST//4,1)),'%.0fs'%(time.time()-t0),flush=True); tl=0
    torch.save(dict(spk=spk.state_dict(),gly=gly.state_dict(),ls=ls.detach().cpu()),TMP+f'M_{arm}_{m}_{seed}.pt')
def evaluate(arm,m,dev):
    """ensemble; glyph position = mean train transform + label-free offset in +-3 px (objective: mean max log-posterior after Sinkhorn, as exp_dec fit_group)"""
    X=torch.tensor(np.load(TMP+f'Z_{m}_b5.npy')[3]).to(dev); img=torch.tensor(np.load(TMP+'img.npy')).float()[:,None].to(dev); ar=torch.arange(N,device=dev); mods=[]; mk=ARMS[arm][1]
    for s in SEEDS:
        c=torch.load(TMP+f'M_{arm}_{m}_{s}.pt',map_location=dev); spk=D.SpkEnc(K.MICE[m],5,GCFG,3).to(dev); gly=D.GlyEnc(m,GCFG,3).to(dev); spk.load_state_dict(c['spk']); gly.load_state_dict(c['gly']); spk.eval(); gly.eval()
        xs=[X.mean(1)] if mk else [X[:,r] for r in range(4)]; mods.append((gly,[spk(x.reshape(N,-1,5),None)[0].float() for x in xs],c['ls'].to(dev),gly.th.mean(0)))
    def sc(dx,dy): return torch.log_softmax(sum(torch.log_softmax(sum(D.scores(e,g(img,None,None,cn+torch.tensor([dx,dy,0.],device=dev))[0].float(),l) for e in fe)/len(fe)*(1. if mk else 2.),1) for g,fe,l,cn in mods)/len(mods),1)
    ob=lambda L:D.sinkL(L).max(1).values.mean().item(); cur=(0.,0.); W=1 if SMOKE else 3; grid={(float(a),float(b)):ob(sc(a,b)) for a in range(-W,W+1) for b in range(-W,W+1)}; cur=max(grid,key=grid.get)
    for st in (.5,.25): c=[(min(max(cur[0]+a*st,-3),3),min(max(cur[1]+b*st,-3),3)) for a in(-1,0,1) for b in(-1,0,1)]; cur=c[int(np.argmax([ob(sc(*q)) for q in c]))]
    L=sc(*cur); acc=lambda A:(A.argmax(1)==ar).float().mean().item(); o=dict(arm=arm,mouse=m,delta=cur,top1=acc(L),sk=acc(D.sinkL(L,50)),nll=-L[ar,ar].mean().item()); print('SUMMARY',json.dumps(o),flush=True); np.save(WK+f'H_{arm}_{m}.npy',L.cpu().numpy().astype(np.float16)); return o
if __name__=='__main__':
    if sys.argv[1]=='worker':
        w,nw=int(sys.argv[2]),int(sys.argv[3]); torch.set_num_threads(1 if torch.cuda.is_available() else 2); dev=torch.device(f'cuda:{w%torch.cuda.device_count()}' if torch.cuda.is_available() else 'cpu')
        for j in JOBS[w::nw]: train(*j,dev)
    else:
        t0=time.time(); print('gpus',torch.cuda.device_count(),flush=True); assert SMOKE or torch.cuda.is_available(),'no GPU'; os.makedirs(WK,exist_ok=True); K.prep(); dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'); torch.set_grad_enabled(False); templates(dev); print('templates %.0fs'%(time.time()-t0),flush=True)
        nw=1 if SMOKE else 4; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),'worker',str(i),str(nw)]) for i in range(nw)]; rc=[p.wait() for p in ps]; print('rc',rc,'%.0fs'%(time.time()-t0),flush=True); assert not any(rc)
        json.dump([evaluate(a,m,dev) for a in ARMS for m in MI],open(WK+'results.json','w')); print('ALL DONE %.0fs'%(time.time()-t0),flush=True)
