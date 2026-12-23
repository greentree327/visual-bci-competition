"""Trial-pair training on the real-trial b5 decoder (Task-2 proxy, session 4 unseen): recipe and seeds of arm "real" of syn.py plus a supervised contrastive loss between
trials of the same glyph in two different train sessions (projection head, temperature .1). Arms = loss weight. usage: python pair.py main | worker WID NW"""
import os,sys,json,time,glob,subprocess; os.environ['SIC_HEADS']='b5'
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__))+'/'; sys.path.insert(0,HERE); import klib as K, dec as D
SMOKE=int(os.environ.get('SMOKE',0)); TMP=K.TMP; WK=K.WK; N=2748; _sk=D.sinkL
if SMOKE: D.sinkL=lambda L,it=10:_sk(L,1)
MI={'mice1':0,'mice2':1}
GCFG=dict(enc='mlp',pdrop=.3,pin=.2,H=1024,L=2,E=256,sess=[0,1,2],aug=dict(gjit=1.0)); EP=1 if SMOKE else 16; STEP0=516
ARMS={'pair05':(.5,0),'pair10':(1.,0)}; SEEDS=[0] if SMOKE else [0,1,2]
JOBS=[(a,m,s) for s in SEEDS for a in ARMS for m in MI]
def cen(a): return a-a.mean(0)
class Dat:
    def __init__(s,m,dev): s.X=torch.tensor(np.load(TMP+f'Z_{m}_b5.npy')).to(dev); s.dev=dev; s.nu=K.MICE[m]
    def batch(s,si,ch):
        B=len(ch); k=torch.where(torch.rand(B,1,1,device=s.dev)<.5,1,2); keep=(torch.rand(B,4,1,device=s.dev).argsort(1).argsort(1)<k).float(); return (s.X[si,ch]*keep).sum(1)/keep.sum(1)
def train(arm,m,seed,dev):
    torch.manual_seed(1000+seed); np.random.seed(seed); pw=ARMS[arm][0]; d=Dat(m,dev); img=torch.tensor(np.load(TMP+'img.npy')).float()[:,None].to(dev); spk=D.SpkEnc(d.nu,5,GCFG,3).to(dev); gly=D.GlyEnc(m,GCFG,3).to(dev); ls=nn.Parameter(torch.tensor(np.log(10.),dtype=torch.float32,device=dev)); pp=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Linear(256,128)).to(dev)
    pn=[(n,p) for q in (spk,gly,pp) for n,p in q.named_parameters() if n!='th']; dc=[p for n,p in pn if p.ndim>1]; lr=1e-3; gr=[dict(params=dc,weight_decay=.05),dict(params=[p for n,p in pn if p.ndim<=1]+[ls],weight_decay=0.),dict(params=[gly.th],weight_decay=0.,lr=3e-3)]
    ST=EP*3*(N*4//256) if not SMOKE else 6; opt=torch.optim.AdamW(gr,lr); sch=torch.optim.lr_scheduler.OneCycleLR(opt,[lr,lr,3e-3],total_steps=ST,pct_start=.15); amp=dev.type=='cuda'; t0=time.time(); tl=0; tp=0
    def noisy(si,ch): x=d.batch(si,ch).reshape(256,d.nu,5); x=x*(torch.rand(256,d.nu,1,device=dev)>.2); return x+.3*torch.randn_like(x)
    for it in range(1,ST+1):
        si=int(torch.randint(3,(1,))); ch=torch.randint(N,(256,),device=dev); sj=(si+int(torch.randint(1,3,(1,))))%3; x=noisy(si,ch); x2=noisy(sj,ch)
        cand=torch.unique(torch.cat([ch,torch.randperm(N,device=dev)[:1024]])); lab=torch.searchsorted(cand,ch)
        with torch.autocast('cuda',enabled=amp): fe,_=spk(x,si); f2,_=spk(x2,sj); ge,_=gly(img[cand],si,cand)
        l=F.cross_entropy(D.scores(fe.float(),ge.float(),ls),lab); lg=F.normalize(pp(fe.float()),dim=1)@F.normalize(pp(f2.float()),dim=1).T/.1; M=(ch[:,None]==ch[None]).float(); M=M/M.sum(1,keepdim=True)
        lp=-.5*((M*torch.log_softmax(lg,1)).sum(1).mean()+(M*torch.log_softmax(lg.T,1)).sum(1).mean()); tl+=l.item(); tp+=lp.item(); l=l+pw*lp; opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(dc,5.); opt.step(); sch.step()
        with torch.no_grad(): ls.clamp_(0,np.log(100.))
        if it%(max(ST//4,1))==0: print(arm,m,seed,'step',it,'/',ST,'ce %.3f pair %.3f'%(tl/max(ST//4,1),tp/max(ST//4,1)),'%.0fs'%(time.time()-t0),flush=True); tl=tp=0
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
        t0=time.time(); print('gpus',torch.cuda.device_count(),flush=True); assert SMOKE or torch.cuda.is_available(),'no GPU'; os.makedirs(WK,exist_ok=True); K.prep(); dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'); torch.set_grad_enabled(False);
        nw=1 if SMOKE else 4; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),'worker',str(i),str(nw)]) for i in range(nw)]; rc=[p.wait() for p in ps]; print('rc',rc,'%.0fs'%(time.time()-t0),flush=True); assert not any(rc)
        json.dump([evaluate(a,m,dev) for a in ARMS for m in MI],open(WK+'results.json','w')); print('ALL DONE %.0fs'%(time.time()-t0),flush=True)
