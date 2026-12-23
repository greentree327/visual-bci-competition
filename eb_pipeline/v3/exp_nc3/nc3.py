"""Variants of the contrastive network on the Task-2 proxy (train sessions 1-3, session 4 unseen). Arms change training only; scoring = nc.py + memory score.
avg: train on means of 1-4 repeats | xday: neural-neural partner from another session | tmpl: learned per-character template added to the image embedding | bs: batch 687 | all. usage: main OUT | worker I NW OUT"""
import nc; from nc import *
ARMS=os.environ.get('ARMS','avg,xday,tmpl,bs,all').split(','); SEEDS3=[int(x) for x in os.environ.get('SEEDS3','0,1').split(',')]; JOBS=[(m,a,s) for s in SEEDS3 for a in ARMS for m in MICE][:int(os.environ.get('NJ',99))]
def train(img,fe,Xl,Al,sh,O,arm,seed,epochs=EP,lr=2e-3,beta=.3,tau=7.5):
    on=lambda k:arm==k or arm=='all' or k in arm.split('+'); torch.backends.cudnn.benchmark=True; torch.manual_seed(seed); np.random.seed(seed); dev=torch.device(DEV); S=len(Xl); _,R,_,U,B=Xl[0].shape; bs=687 if on('bs') else 256; lr=lr*(1.4 if on('bs') else 1)
    net=V.NeuroCLIPNet(n_units=U,n_bins=B,n_sessions=S,in_ch_vis=fe.out_ch,emb_dim=256,d_model=256).to(dev); net.tmpl=torch.nn.Parameter(torch.zeros(N,256,device=dev)); gp=[{'params':[p for n,p in net.named_parameters() if n!='tmpl'],'weight_decay':2e-4},{'params':[net.tmpl],'weight_decay':.05}]
    r=torch.as_tensor(img).to(dev); X=torch.stack([torch.as_tensor(x) for x in Xl]).to(dev); A=torch.stack([torch.as_tensor(a) for a in Al]).to(dev); O=torch.as_tensor(O).to(dev); sh=torch.as_tensor(sh).to(dev); spe=-(-N//bs); opt=torch.optim.AdamW(gp,lr=lr); sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,epochs=epochs,steps_per_epoch=spe,pct_start=.15,anneal_strategy='cos'); scl=torch.amp.GradScaler('cuda'); ema=None; rng=np.random.default_rng(seed+1777); amp=lambda:torch.autocast('cuda',dtype=torch.float16)
    def draw(s,idx,avoid=None):          # mean of k random repeats of each character; avoid = keep clear of these repeats
        k=int(rng.choice([1,1,2,3,4] if avoid is None else [1,1,2])) if on('avg') else (2 if rng.random()<.25 and avoid is None else 1); o=torch.rand(len(idx),R,device=dev)
        if avoid is not None and avoid[0]==s: o.scatter_(1,avoid[1],9.); k=min(k,R-avoid[1].shape[1])
        o=o.argsort(1)[:,:max(k,1)]; q=X[s,idx[:,None],o].mean(1); a=A[s,idx[:,None],o].mean(1); return q,a,o
    net.train()
    for ep in range(epochs):
        perm=torch.randperm(N,device=dev)
        for st in range(0,N,bs):
            idx=perm[st:st+bs]; b=len(idx)
            if b<16: continue
            e=torch.eye(b,device=dev); t1=(1-beta)*e+beta*torch.softmax(O[idx][:,idx]/tau,1); t2=(1-beta)*e+beta*torch.softmax(O[idx][:,idx].T/tau,1); opt.zero_grad(set_to_none=True); tot=0.; sc=net.logit_scale.exp().clamp(max=50)
            ce=lambda L:.5*(-(t1*F.log_softmax(L,1)).sum(1).mean()-(t2*F.log_softmax(L.T,1)).sum(1).mean())
            for s in range(S):
                j=torch.randint(-1,2,(2,b),device=dev).float(); xv=fe(V.warp_raw_bicubic(r[idx],sh[s,0]+j[0],sh[s,1]+j[1])); x1,a1,o1=draw(s,idx); su=None if rng.random()<.35 else s
                s2=int(rng.integers(S)) if on('xday') else s; k_=o1 if o1.shape[1]<R else o1[:,:R-1]; x2,a2,_=draw(s2,idx,(s,k_)); w=.3 if on('xday') else .15; u2=su if s2==s else (None if su is None else s2)
                with amp(): zv=net.encode_visual(xv); z1=net.encode_neural(x1,a1,su); z2=net.encode_neural(x2,a2,u2)
                zv=zv.float()
                if on('tmpl') and rng.random()<.6: zv=F.normalize(zv+net.tmpl[idx],dim=1)
                tot=tot+(ce(sc*z1.float()@zv.T)+w*ce(sc*z1.float()@z2.float().T))/S
            loss=tot+net.reg_loss(); scl.scale(loss).backward(); scl.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(),2.); scl.step(opt); scl.update(); sch.step()
            if ep>=int(epochs*.55):
                with torch.no_grad():
                    d=.992 if not on('bs') else .98
                    if ema is None: ema=[p.detach().clone() for p in net.parameters()]
                    else:
                        for q,p in zip(ema,net.parameters()): q.mul_(d).add_(p.detach(),alpha=1-d)
    with torch.no_grad():
        for p,q in zip(net.parameters(),ema): p.copy_(q)
        for mod in net.modules():
            if isinstance(mod,(torch.nn.BatchNorm1d,torch.nn.BatchNorm2d)): mod.reset_running_stats(); mod.momentum=None
        for s in range(S):
            for st in range(0,N,256):
                with amp():
                    net.encode_visual(fe(V.warp_raw_bicubic(r[st:st+256],sh[s,0],sh[s,1])))
                    for k in range(R): net.encode_neural(X[s,st:st+256,k],A[s,st:st+256,k],s,False)
                    net.encode_neural(X[s,st:st+256,0],A[s,st:st+256,0],None,False)
        net.eval(); M=torch.zeros(N,256,device=dev)
        for s in range(S):
            for k in range(R):
                with amp(): M+=torch.cat([net.encode_neural(X[s,i:i+256,k],A[s,i:i+256,k],None) for i in range(0,N,256)]).float()
    return net,F.normalize(M,dim=1),(net.tmpl.detach() if on('tmpl') else None)
def run3(i,nw,out):
    dev=torch.device(DEV); img=(np.load(ROOT+'train/pictures.npz',allow_pickle=False)['images']/255.).astype(np.float32)[:,None]; O=table((img>=.5).astype(np.float32),dev); fe=V.DifferentiableGaborDoG(2,True).to(dev); C={}; ar=torch.arange(N,device=dev)
    for m,arm,s in [j for j in JOBS if list(MICE).index(j[0])==i%2] if nw==2 else JOBS[i::nw]:
        t=time.time()
        if m not in C: C[m]=prep(m,'anscombe')
        X,A,Xt,At=C[m]; tp=time.time()-t; sh=np.array(SH[m],np.float32); sh=sh-sh.mean(0); net,M,tm=train(img,fe,X,A,sh,O,arm,9300+13*s+(0 if m=='mice1' else 7)); tt=time.time()-t-tp
        zn,zv0,sc=evaluate(net,img,fe,Xt,At,dev); zv=zv0 if tm is None else (lambda y,x:F.normalize(zv0(y,x)+tm,dim=1)); zm=F.normalize(zn.mean(1),dim=1)
        LL=lambda y,x:sc*zm@F.normalize(sum(zv(y+a,x+b) for a in(-1,0,1) for b in(-1,0,1)),dim=1).T
        G={(y,x):sink(LL(y,x)).exp().max(1).values.mean().item() for y in range(-R,R+1) for x in range(-R,R+1)}; y,x=max(G,key=G.get); L=LL(y,x); mg=torch.zeros(N,N,device=dev); T=.5
        for k in range(4): mg+=T*torch.logsumexp(torch.stack([sc*zn[:,k]@zv(y+a,x+b).T/T-.15*(a*a+b*b) for a in range(-GZ,GZ+1) for b in range(-GZ,GZ+1)]),0)
        mem=sc*zm@M.T; zv=zv0 if tm is None else zv
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): z4=torch.cat([net.encode_neural(torch.tensor(Xt[j:j+256].mean(1)).to(dev),torch.tensor(At[j:j+256].mean(1)).to(dev),None) for j in range(0,N,256)]).float()
        m4=torch.logsumexp(torch.stack([sc*z4@zv(y+a,x+b).T-.3*(a*a+b*b) for a in(-1,0,1) for b in(-1,0,1)]),0); acc=lambda q:round((q.argmax(1)==ar).float().mean().item(),4); nl=lambda q:round(min(-torch.log_softmax(w*q,1)[ar,ar].mean().item() for w in(.2,.35,.5,.7,1,1.4,2,2.8,4)),4)
        print('SUMMARY',json.dumps(dict(m=m,arm=arm,s=s,train=round(tt),pos=(y,x),tta=(acc(L),nl(L)),gaze=(acc(mg),acc(sink(mg)),nl(mg)),mem=(acc(mem),nl(mem)),m4=(acc(m4),nl(m4)))),flush=True)
        c=lambda q:(q-q.max(1,keepdim=True).values).clamp(min=-60).half().cpu().numpy(); np.savez_compressed(out+f'/NC_{m}_{arm}_{s}.npz',gaze=c(mg),mem=c(mem),m4=c(m4))
if __name__=='__main__':
    if sys.argv[1]=='worker': run3(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
    else:
        n=torch.cuda.device_count(); assert n,'no GPU'; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),'worker',str(i),str(n),sys.argv[2]],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),PYTHONUNBUFFERED='1')) for i in range(n)]; rc=[p.wait() for p in ps]; print('rc',rc,flush=True); assert not any(rc)
