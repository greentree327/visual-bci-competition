"""Real-trial b5 decoder (arm "real" of syn.py) for Task 3 and for production. Groups: p3 = train repeats 1-3 of sessions 1-4, test repeat 4 (Task-3 proxy);
full = all repeats of sessions 1-4, scores the real Task-3 rows and the real Task-2 rows of session 5 (label-free position). usage: python syn3.py main | worker WID NW"""
import os,sys,json,time,glob,subprocess; os.environ['SIC_HEADS']='b5'
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__))+'/'; sys.path.insert(0,HERE); import klib as K, dec as D
SMOKE=int(os.environ.get('SMOKE',0)); TMP=K.TMP; WK=K.WK; N=2748; _sk=D.sinkL
if SMOKE: D.sinkL=lambda L,it=10:_sk(L,1)
MI={'mice1':0,'mice2':1}
GCFG=dict(enc='mlp',pdrop=.3,pin=.2,H=1024,L=2,E=256,sess=[0,1,2,3],aug=dict(gjit=1.0)); EP=1 if SMOKE else 16; STEP0=516
ARMS={'p3':[0,1,2],'full':[0,1,2,3]}; SEEDS=[0] if SMOKE else [0,1,2,3,4,5]
JOBS=[(a,m,s) for s in SEEDS for a in ARMS for m in MI]
def cen(a): return a-a.mean(0)
class Dat:
    def __init__(s,m,dev,reps):
        s.X=torch.tensor(np.load(TMP+f'Z_{m}_b5.npy')[:,:,reps]).to(dev); s.dev=dev; s.nu=K.MICE[m]; s.nr=len(reps)
    def batch(s,si,ch):
        B=len(ch); k=torch.where(torch.rand(B,1,1,device=s.dev)<.5,1,2); keep=(torch.rand(B,s.nr,1,device=s.dev).argsort(1).argsort(1)<k).float(); return (s.X[si,ch]*keep).sum(1)/keep.sum(1)
def train(arm,m,seed,dev):
    torch.manual_seed(1000+seed); np.random.seed(seed); d=Dat(m,dev,ARMS[arm]); img=torch.tensor(np.load(TMP+'img.npy')).float()[:,None].to(dev); spk=D.SpkEnc(d.nu,5,GCFG,4).to(dev); gly=D.GlyEnc(m,GCFG,4).to(dev); ls=nn.Parameter(torch.tensor(np.log(10.),dtype=torch.float32,device=dev))
    pn=[(n,p) for q in (spk,gly) for n,p in q.named_parameters() if n!='th']; dc=[p for n,p in pn if p.ndim>1]; lr=1e-3; gr=[dict(params=dc,weight_decay=.05),dict(params=[p for n,p in pn if p.ndim<=1]+[ls],weight_decay=0.),dict(params=[gly.th],weight_decay=0.,lr=3e-3)]
    ST=EP*4*(N*d.nr//256) if not SMOKE else 6; opt=torch.optim.AdamW(gr,lr); sch=torch.optim.lr_scheduler.OneCycleLR(opt,[lr,lr,3e-3],total_steps=ST,pct_start=.15); amp=dev.type=='cuda'; t0=time.time(); tl=0
    for it in range(1,ST+1):
        si=int(torch.randint(4,(1,))); ch=torch.randint(N,(256,),device=dev); x=d.batch(si,ch).reshape(256,d.nu,5); x=x*(torch.rand(256,d.nu,1,device=dev)>.2); x=x+.3*torch.randn_like(x)
        cand=torch.unique(torch.cat([ch,torch.randperm(N,device=dev)[:1024]])); lab=torch.searchsorted(cand,ch)
        with torch.autocast('cuda',enabled=amp): fe,_=spk(x,si); ge,_=gly(img[cand],si,cand)
        l=F.cross_entropy(D.scores(fe.float(),ge.float(),ls),lab); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(dc,5.); opt.step(); sch.step(); tl+=l.item()
        with torch.no_grad(): ls.clamp_(0,np.log(100.))
        if it%(max(ST//4,1))==0: print(arm,m,seed,'step',it,'/',ST,'ce %.3f'%(tl/max(ST//4,1)),'%.0fs'%(time.time()-t0),flush=True); tl=0
    torch.save(dict(spk=spk.state_dict(),gly=gly.state_dict(),ls=ls.detach().cpu()),TMP+f'M_{arm}_{m}_{seed}.pt')
def evaluate(arm,m,dev):
    img=torch.tensor(np.load(TMP+'img.npy')).float()[:,None].to(dev); ar=torch.arange(N,device=dev); nu=K.MICE[m]; mods=[]
    for s in SEEDS:
        c=torch.load(TMP+f'M_{arm}_{m}_{s}.pt',map_location=dev); spk=D.SpkEnc(nu,5,GCFG,4).to(dev); gly=D.GlyEnc(m,GCFG,4).to(dev); spk.load_state_dict(c['spk']); gly.load_state_dict(c['gly']); spk.eval(); gly.eval(); mods.append((spk,gly,c['ls'].to(dev)))
    acc=lambda A:(A.argmax(1)==ar).float().mean().item(); st=np.load(TMP+f'stat_{m}_b5.npz')
    for si in range(4):
        if arm=='p3': x=torch.tensor(np.load(TMP+f'Z_{m}_b5.npy')[si,:,3]); ids=None
        else: X,ids,_=K.load_raw(f'test/task3/{m}/session{si+1}.npz',nu); x=torch.tensor(((K.feat(X,'b5')-st['mu'][si])/st['sd'][si]).astype(np.float32))
        L=torch.log_softmax(sum(torch.log_softmax(D.scores(sp(x.to(dev).reshape(len(x),nu,5),si)[0].float(),g(img,si)[0].float(),l),1) for sp,g,l in mods)/len(mods),1)
        if arm=='p3': print('SUMMARY T3',m,'session',si+1,'top1 %.4f sk %.4f nll %.3f'%(acc(L),acc(D.sinkL(L,50)),-L[ar,ar].mean().item()),flush=True)
        np.savez(WK+f'T3_{arm}_{m}_{si+1}.npz',L=L.cpu().numpy().astype(np.float16),ids=np.zeros(0) if ids is None else ids)
    if arm=='p3': return
    X,ids,_=K.load_raw(f'test/task2/{m}/session5.npz',nu); f=K.feat(X,'b5'); assert len(ids)==N and len(f)==4*N and (np.diff(np.load(K.ROOT+f'test/task2/{m}/session5.npz')['group_ptr'])==4).all(); u=ids; f=f.reshape(N,4,-1); f=torch.tensor(((f-f.mean((0,1)))/(f.std((0,1))+1e-6)).astype(np.float32)).to(dev)
    fe=[[sp(f[:,r].reshape(N,nu,5),None)[0].float() for r in range(4)] for sp,_,_ in mods]
    def sc(dx,dy): return torch.log_softmax(sum(torch.log_softmax(sum(D.scores(e,g(img,None,None,g.th.mean(0)+torch.tensor([dx,dy,0.],device=dev))[0].float(),l) for e in q)/4*2.,1) for q,(_,g,l) in zip(fe,mods))/len(mods),1)
    ob=lambda L:D.sinkL(L).max(1).values.mean().item(); W=1 if SMOKE else 3; grid={(float(a),float(b)):ob(sc(a,b)) for a in range(-W,W+1) for b in range(-W,W+1)}; cur=max(grid,key=grid.get)
    for q_ in (.5,.25): c=[(min(max(cur[0]+a*q_,-3),3),min(max(cur[1]+b*q_,-3),3)) for a in(-1,0,1) for b in(-1,0,1)]; cur=c[int(np.argmax([ob(sc(*q)) for q in c]))]
    L=sc(*cur); print('SUMMARY T2 session5',m,'offset',cur,'mean transform',torch.stack([g.th.mean(0) for _,g,_ in mods]).mean(0).tolist(),'unique argmax %.3f'%(len(L.argmax(1).unique())/N),flush=True); np.savez(WK+f'T2_{m}.npz',L=L.cpu().numpy().astype(np.float16),ids=u)
if __name__=='__main__':
    if sys.argv[1]=='worker':
        w,nw=int(sys.argv[2]),int(sys.argv[3]); torch.set_num_threads(1 if torch.cuda.is_available() else 2); dev=torch.device(f'cuda:{w%torch.cuda.device_count()}' if torch.cuda.is_available() else 'cpu')
        for j in JOBS[w::nw]: train(*j,dev)
    else:
        t0=time.time(); print('gpus',torch.cuda.device_count(),flush=True); assert SMOKE or torch.cuda.is_available(),'no GPU'; os.makedirs(WK,exist_ok=True); K.prep(); dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'); torch.set_grad_enabled(False);
        nw=1 if SMOKE else 4; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),'worker',str(i),str(nw)]) for i in range(nw)]; rc=[p.wait() for p in ps]; print('rc',rc,'%.0fs'%(time.time()-t0),flush=True); assert not any(rc)
        [evaluate(a,m,dev) for a in ARMS for m in MI]; print('ALL DONE %.0fs'%(time.time()-t0),flush=True)
