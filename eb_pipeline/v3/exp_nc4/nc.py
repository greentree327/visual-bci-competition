"""Test of the public v10 "NeuroCLIP" network on our Task-2 proxy: trained on sessions 1-3, session 4 unseen, row = character. Arms: count transform.
usage: main OUT | worker I NW OUT"""
import os,sys,json,time,subprocess; H=os.path.dirname(os.path.abspath(__file__))+'/'; sys.path.insert(0,H)
import numpy as np,torch,torch.nn.functional as F,v10parts as V
ROOT=os.environ.get('SIC_DATA') or [dp for dp,_,fn in os.walk('/kaggle/input') if 'pictures.npz' in fn][0][:-5]
DEV=os.environ.get('DEV','cuda'); N=2748; MICE={'mice1':134,'mice2':78}; EP=int(os.environ.get('EP',100)); SEEDS=range(int(os.environ.get('NS',3))); JOBS=[(m,a,s) for s in SEEDS for a in('anscombe','pow75') for m in MICE][:int(os.environ.get('NJ',99))]
SH={'mice1':[(.25,-3.18),(1.70,-1.06),(-2.19,2.81)],'mice2':[(-2.19,.72),(2.46,-1.00),(-.46,.27)]}     # our learned glyph positions (dy,dx), sessions 1-3
GZ=int(os.environ.get('GZ',3)); R=int(os.environ.get('GR',4))
def prep(m,arm):
    U=MICE[m]; ev=[];pre=[];aux=[]
    for s in range(1,5):
        d=dict(np.load(ROOT+f'train/{m}/session{s}.npz',allow_pickle=False)); o=np.argsort(d['target'],kind='stable'); assert (d['target'][o].reshape(N,4)==np.arange(N)[:,None]).all()
        x=V._raised_cos_per_trial(d,U,np.linspace(38.,245.,12),24.); x=np.sqrt(x+.375) if arm=='anscombe' else (x+.1)**.75; p=np.sqrt(V._bin_per_trial(d,U,[0.,18.,35.])+.375); a=V.extract_fine_spike_tensors(d,U)[1]
        g=lambda q:q[o].reshape(N,4,*q.shape[1:]).astype(np.float32); ev.append(g(x)); pre.append(g(p)); aux.append(V.zscore_session(g(a))[0])
    tr,te=V.preprocess_train_and_test_cross_day(ev[:3],pre[:3],ev[3],pre[3]); W=V.fit_unit_spatial_whitener(tr); mk=lambda y:V.make_dual_channel_neural(y,W)
    return [mk(y) for y in tr],aux[:3],mk(te),aux[3]
def table(img,dev):       # overlap table for the soft targets: best F1 over +-2 px (their soft weights are nearly one-hot, so the exact score is not needed)
    x=torch.tensor(img[:,0]).to(dev); f=x.flatten(1); n=f.sum(1); O=torch.zeros(len(x),len(x),device=dev)
    for a in range(-2,3):
        for b in range(-2,3): O=torch.maximum(O,2*(torch.roll(x,(a,b),(1,2)).flatten(1)@f.T)/(n[:,None]+n[None]))
    return (100*O).cpu().numpy()
def sink(L,it=30):
    L=torch.log_softmax(L.double(),1)
    for _ in range(it): L=L-torch.logsumexp(L,0,keepdim=True); L=L-torch.logsumexp(L,1,keepdim=True)
    return L
@torch.no_grad()
def evaluate(net,img,fe,Xt,At,dev):
    amp=lambda:torch.autocast('cuda',dtype=torch.float16); r=torch.tensor(img).to(dev); X=torch.tensor(Xt).to(dev); A=torch.tensor(At).to(dev); zn=[]
    for k in range(4):
        with amp(): zn.append(torch.cat([net.encode_neural(X[i:i+256,k],A[i:i+256,k],None) for i in range(0,N,256)]).float())
    zn=torch.stack(zn,1); g={}; f=lambda v:torch.tensor(float(v),device=dev)
    @torch.no_grad()
    def zv(y,x):
        if (y,x) not in g:
            with amp(): g[y,x]=torch.cat([net.encode_visual(fe(V.warp_raw_bicubic(r[i:i+256],f(y),f(x)))) for i in range(0,N,256)]).float()
        return g[y,x]
    return zn,zv,float(net.logit_scale.exp().clamp(max=50))
def run(i,nw,out):
    dev=torch.device(DEV); img=(np.load(ROOT+'train/pictures.npz',allow_pickle=False)['images']/255.).astype(np.float32)[:,None]; O=table((img>=.5).astype(np.float32),dev); fe=V.DifferentiableGaborDoG(2,True).to(dev); C={}; ar=torch.arange(N,device=dev)
    for m,arm,s in JOBS[i::nw]:
        t=time.time()
        if (m,arm) not in C: C.clear(); C[m,arm]=prep(m,arm)
        X,A,Xt,At=C[m,arm]; tp=time.time()-t; sh=np.array(SH[m],np.float32); sh=sh-sh.mean(0); net=V.train_neuroclip(img,fe,X,A,sh,O,epochs=EP,batch_size=int(os.environ.get('BS',256)),seed=9300+13*s+(0 if m=='mice1' else 7),device=DEV); tt=time.time()-t-tp
        zn,zv,sc=evaluate(net,img,fe,Xt,At,dev); zm=F.normalize(zn.mean(1),dim=1)
        def LL(y,x,w=1): return sc*zm@F.normalize(sum(zv(y+a,x+b) for a in range(-w,w+1) for b in range(-w,w+1)),dim=1).T
        ob=lambda L:sink(L).exp().max(1).values.mean().item(); G={(y,x):ob(LL(y,x)) for y in range(-R,R+1) for x in range(-R,R+1)}; y,x=max(G,key=G.get)    # label-free position of the unseen session
        L=LL(y,x); acc=lambda q:(q.argmax(1)==ar).float().mean().item(); mg=torch.zeros(N,N,device=dev); T=.5
        for k in range(4): mg+=T*torch.logsumexp(torch.stack([sc*zn[:,k]@zv(y+a,x+b).T/T-.15*(a*a+b*b) for a in range(-GZ,GZ+1) for b in range(-GZ,GZ+1)]),0)
        print('SUMMARY',json.dumps(dict(m=m,arm=arm,s=s,prep=round(tp),train=round(tt),pos=(y,x),top1=acc(L),sk=acc(sink(L)),nll=-torch.log_softmax(L,1)[ar,ar].mean().item(),gaze_top1=acc(mg),gaze_sk=acc(sink(mg)))),flush=True)
        c=lambda q:(q-q.max(1,keepdim=True).values).clamp(min=-60).half().cpu().numpy(); np.savez_compressed(out+f'/NC_{m}_{arm}_{s}.npz',tta=c(L),gaze=c(mg),pos=np.array([y,x]))
if __name__=='__main__':
    if sys.argv[1]=='worker': run(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
    else:
        n=torch.cuda.device_count(); assert n,'no GPU'; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),'worker',str(i),str(n),sys.argv[2]],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),PYTHONUNBUFFERED='1')) for i in range(n)]; rc=[p.wait() for p in ps]; print('rc',rc,flush=True); assert not any(rc)
