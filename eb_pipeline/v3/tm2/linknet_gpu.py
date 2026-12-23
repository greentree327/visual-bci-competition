"""siclink-enc-link-1: GPU screen of trial-to-trial link networks (private, no internet, no submission). Needs only the official competition data.
Model: does trial j directly follow trial i? Trained label-free on cuts INSIDE trials (history before the cut -> next 40 ms), then applied to real trial boundaries.
Outputs in /kaggle/working: summary.json (rewritten after every configuration), <config>_<mouse>.pt"""
import os,sys,time,json,math,numpy as np,torch,torch.nn as nn,torch.nn.functional as FN
SMOKE='--smoke' in sys.argv; R0=[a for a in sys.argv[1:] if not a.startswith('--')]; DEV='cuda' if torch.cuda.is_available() else 'cpu'; OUT='/kaggle/working/' if os.path.isdir('/kaggle/working') else './'; T0=time.time(); LIMIT=8.0*3600; N=2748; UN={'mice1':134,'mice2':78}
if R0: ROOT=R0[0]
else:
    h=[r for r,_,f in os.walk('/kaggle/input') if r.endswith('train/mice1') and 'session1.npz' in f]; assert h,'competition data not attached'; ROOT=h[0][:-len('train/mice1')]
print('device',DEV,torch.cuda.get_device_name(0) if DEV=='cuda' else '','data',ROOT,flush=True)
def load(f,U,lab=False):
    d=np.load(os.path.join(ROOT,f),allow_pickle=False); p=d['trial_ptr']; n=len(p)-1; x=np.zeros((n,U,250),np.uint8); np.add.at(x,(np.repeat(np.arange(n),np.diff(p)),d['unit_index'],np.minimum(d['spike_samples']//30,249)),1); return x[np.argsort(d['target'],kind='stable')] if lab else x
def cum(x): c=np.zeros(x.shape[:2]+(251,),np.int16); np.cumsum(x,-1,out=c[...,1:],dtype=np.int16); return torch.from_numpy(c)
rng=np.random.default_rng(0); held=np.isin(np.repeat(np.arange(N),4),rng.permutation(N)[:500])   # same 500 held-out characters as the CPU experiments
COARSE=([0,2,5,10,20,40,80,130,190],[0,20,40]); FINE=([0,1,2,3,5,8,12,18,26,38,55,80,120,190],[0,2,5,10,20,40])
CFG={'base':dict(b=COARSE,h=512,k=96,jit=0,dr=.5),'jitter':dict(b=COARSE,h=512,k=96,jit=1,dr=.5),'wide':dict(b=COARSE,h=2048,k=256,jit=1,dr=.6),'fine':dict(b=FINE,h=1024,k=128,jit=1,dr=.6),'finewide':dict(b=FINE,h=2048,k=256,jit=1,dr=.7),'gru':dict(b=COARSE,h=768,k=128,jit=1,dr=.5,gru=1)}
def feat(c,t,e,s):  # c [n,U,251] on DEV; square-root counts per window; order: window, then unit
    f=c.float(); return torch.cat([(f[...,max(t+s*a,t+s*b)]-f[...,min(t+s*a,t+s*b)]+.375).sqrt() for a,b in zip(e[:-1],e[1:])],1)
class Net(nn.Module):
    def __init__(s,g,U,w):
        super().__init__(); s.g=g; s.U=U; H,Y=g['b']; s.nh,s.ny=len(H)-1,len(Y)-1; h,k,d=g['h'],g['k'],g['dr']; mk=lambda i,o:nn.Sequential(nn.Linear(i,h),nn.GELU(),nn.Dropout(d),nn.Linear(h,h),nn.GELU(),nn.Dropout(d-.1),nn.Linear(h,o)); x=256 if g.get('gru') else 0
        if x: s.inp=nn.Linear(U,192); s.rnn=nn.GRU(192,x,batch_first=True)
        s.w=nn.Parameter(w.clone()); s.a=nn.Parameter(torch.tensor(.6)); s.f=mk(w.shape[0]+s.nh+w.shape[1]+x,k); s.v=mk(w.shape[1]+s.ny,k+1); nn.init.normal_(s.v[-1].weight,std=.003); nn.init.zeros_(s.v[-1].bias)
    def forward(s,x,y,iR,iS,q=None):
        rt=lambda z,k:z.view(len(z),k,s.U).mean(2)*3; p=x@s.w; xd,yd=x,y
        if s.training: xd=(x.view(-1,s.nh,s.U)*(torch.rand(1,1,s.U,device=x.device)>.15)).flatten(1); yd=(y.view(-1,s.ny,s.U)*(torch.rand(1,1,s.U,device=x.device)>.15)).flatten(1)
        i=[xd,rt(x,s.nh),p]
        if q is not None: i.append(s.rnn(FN.dropout(FN.gelu(s.inp(q)),.3,s.training))[0][:,-1])
        u=s.f(torch.cat(i,1)); v=s.v(torch.cat([yd,rt(y,s.ny)],1)); B=.5*(((y@iS)*y).sum(1)-((y@iR)*y).sum(1)); return s.a*((p@iR)@y.T-.5*((p@iR)*p).sum(1)[:,None]+B)+u@v[:,:-1].T/4+v[:,-1]
def seq(c,t,U): f=c.float(); return torch.stack([(f[...,t-5*i]-f[...,t-5*i-5]) for i in range(37,-1,-1)],1)   # 38 bins of 5 ms before the cut
z=lambda X:(X-X.mean(0))/(X.std(0)+.05)
def balance(Q,T):
    Q=Q*T; r=torch.zeros(len(Q),device=Q.device)
    for _ in range(4): k=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-k,1)
    return (Q+r[:,None]-k+math.log(len(Q))).clamp(max=12)
def blocks(l): n=len(l)//4; return torch.log(.36+.04*l.exp().view(n,4,n,4).sum((1,3)))
def train(m,name,D,G,lin):
    g=CFG[name]; U=UN[m]; H,Y=g['b']; w,iR,iS=lin; torch.manual_seed(0); net=Net(g,U,w).to(DEV); dec=[p for n_,p in net.named_parameters() if n_ not in('w','a')]; o=torch.optim.AdamW([dict(params=[net.a],lr=1e-3,weight_decay=0.),dict(params=[net.w],lr=3e-5,weight_decay=0.),dict(params=dec,lr=8e-4,weight_decay=.2)]); BS=256 if SMOKE else 2048; EP=1 if SMOKE else 24; jobs=[(s,i) for s in range(5) for i in range(len(D[s])//BS)]; jobs=jobs[:6] if SMOKE else jobs; sc=torch.optim.lr_scheduler.OneCycleLR(o,[1e-3,3e-5,8e-4],total_steps=EP*len(jobs)+1); r=np.random.default_rng(1); hist=[]
    cuts=list(range(190,211)) if g['jit'] else [190,200,210]; st={}
    with torch.no_grad():
        for s in range(5):
            for t in sorted(set([*cuts[::5],190,200,210])): x,y=feat(D[s],t,H,-1),feat(D[s],t,Y,1); st[s,t]=(x.mean(0),x.std(0)+.05,y.mean(0),y.std(0)+.05); del x,y
    near=lambda s,t:st[s,min((q for q_,q in st if q_==s),key=lambda q:abs(q-t))]
    def ev():
        net.eval(); q_=[]
        with torch.no_grad():
            for s in range(4): c=G[s][torch.from_numpy(held)].to(DEV); a=st[s,210]; q=net((feat(c,210,H,-1)-a[0])/a[1],(feat(c,210,Y,1)-a[2])/a[3],iR,iS,seq(c,210,U) if g.get('gru') else None); n=len(q); q_.append([math.log(n)-FN.cross_entropy(q.T,torch.arange(n,device=DEV)).item(),(q.argmax(0)==torch.arange(n,device=DEV)).float().mean().item()])
        net.train(); return np.mean(q_,0).tolist()
    best=(-9,None)
    for e in range(EP):
        pm=[torch.randperm(len(d)) for d in D]; L=0.
        for j in r.permutation(len(jobs)):
            s,i=jobs[j]; t=int(r.choice(cuts)); c=D[s][pm[s][i*BS:(i+1)*BS].to(D[s].device)].to(DEV); a=near(s,t); q=net((feat(c,t,H,-1)-a[0])/a[1],(feat(c,t,Y,1)-a[2])/a[3],iR,iS,seq(c,t,U) if g.get('gru') else None); y=torch.arange(len(q),device=DEV); l=(FN.cross_entropy(q,y)+FN.cross_entropy(q.T,y))/2; o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),5.); o.step(); sc.step(); L+=l.item()/len(jobs)
        if e%4==3 or e==EP-1: v=ev(); hist.append([e+1,round(math.log(BS)-L,3)]+[round(x,4) for x in v]); print(m,name,'epoch',*hist[-1],f'a {net.a.item():.2f} {time.time()-T0:.0f}s',flush=True)
    torch.save(net.state_dict(),OUT+f'{name}_{m}.pt'); net.eval(); A=[]
    with torch.no_grad():   # real boundaries: training trials only, history from the end of trial i, first 40 ms of trial j
        for s in range(4):
            c=G[s].to(DEV); c=c[:512] if SMOKE else c; X=z(feat(c,250,H,-1)); B=z(feat(c,0,Y,1)); q=seq(c,250,U) if g.get('gru') else None; Q=torch.cat([net(X[i:i+2048],B,iR,iS,None if q is None else q[i:i+2048]) for i in range(0,len(X),2048)]); del X,B,q; A.append({T:blocks(balance(Q,T)).cpu() for T in(.6,.8,1.)}); del Q
    return hist,A
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p
RES={}; AL={}
def save(): json.dump(RES,open(OUT+'summary.json','w'),indent=1)
for m in('mice2','mice1'):
    U=UN[m]; G=[];D=[]
    for s in(1,2,3,4): x=load(f'train/{m}/session{s}.npz',U,True); G.append(cum(x)); D.append(cum(np.concatenate([x[~held],load(f'test/task1/{m}/session{s}.npz',U),load(f'test/task3/{m}/session{s}.npz',U)]))); del x
    D.append(cum(load(f'test/task2/{m}/session5.npz',U))); D=[d[:1500] if SMOKE else d.to(DEV) for d in D]; print(m,'loaded',[len(d) for d in D],f'{time.time()-T0:.0f}s',flush=True); LIN={}
    for name,g in CFG.items():
        if time.time()-T0>LIMIT: print('time limit reached, stopping',flush=True); break
        key=str(g['b'])
        if key not in LIN:   # linear-Gaussian start
            GG=CC=YY=0.;k=0
            for d in D:
                for t in(190,200,210):
                    for i in range(0,len(d),8192) if False else (0,): X,B=z(feat(d.to(DEV),t,g['b'][0],-1)),z(feat(d.to(DEV),t,g['b'][1],1)); GG=GG+(X.T@X).double(); CC=CC+(X.T@B).double(); YY=YY+(B.T@B).double(); k+=len(X); del X,B
            w=torch.linalg.solve(GG+9e4*torch.eye(len(GG),device=DEV,dtype=torch.float64),CC); R=(YY-w.T@CC-CC.T@w+w.T@GG@w)/k; sh=lambda S:.9*S+.1*torch.diag(torch.diag(S)); LIN[key]=(w.float(),torch.linalg.inv(sh(R)).float(),torch.linalg.inv(sh(YY/k)).float()); del GG,CC,YY
        hist,A=train(m,name,D,G,LIN[key]); RES[f'{m}/{name}']=dict(history=hist); AL[m,name]=A; save()
        if DEV=='cuda': torch.cuda.empty_cache()
    del D,G
# real-boundary check: order from the other recordings (all configurations averaged), evidence of the left-out recording at those links minus the same with scrambled characters
names=[n for n in CFG if ('mice1',n) in AL and ('mice2',n) in AL]
if names:
    n=len(AL['mice1',names[0]][0][.8]); pri=math.log(5/n); ref={(m,s):sum(AL[m,k][s][.8] for k in names)/len(names) for m in UN for s in range(4)}; S=sum(ref.values()); g_=torch.Generator().manual_seed(0); pm=torch.randperm(n,generator=g_)
    for m in UN:
        P=[norm(torch.sigmoid(S-ref[m,s]+pri)) for s in range(4)]
        for k in names: RES[f'{m}/{k}']['boundary_gain']={str(T):round(float(np.mean([((P[s]-P[s][pm][:,pm])*AL[m,k][s][T]).sum().item()/(5*n) for s in range(4)])),4) for T in(.6,.8,1.)}; print(m,k,RES[f'{m}/{k}'],flush=True)
    for k in names+['average']:
        S_=S if k=='average' else sum(AL[m,k][s][.8] for m in UN for s in range(4)); p=torch.sigmoid(S_+pri); p.fill_diagonal_(0); p_=[]
        q=torch.sigmoid(sum((ref[m,s] if k=='average' else AL[m,k][s][.8])[r_][:,r_] for m in UN for s in range(4) for r_ in [torch.randperm(n,generator=g_)])+pri); q.fill_diagonal_(0); RES[f'links/{k}']=dict(over_09=int((p>.9).sum()),over_099=int((p>.99).sum()),scrambled_over_09=int((q>.9).sum())); print('links',k,RES[f'links/{k}'],flush=True)
save(); print('DONE',f'{time.time()-T0:.0f}s',flush=True)
