"""Is the single Task-3 trial of a character preceded by the SAME character on every day? Early vectors (0-30 ms, white) of Task-3 rows, paired across days/through their posterior identity; null = scrambled characters."""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
N=2748; rng=np.random.default_rng(0); sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375); R=7500; NB=50
def raw(f,U):
    d=np.load(f,allow_pickle=False); n=len(d['trial_ptr'])-1; tr=np.repeat(np.arange(n),np.diff(d['trial_ptr'])); b=np.minimum(d['spike_samples'].astype(int)*NB//R,NB-1); x=np.zeros((n,U,NB),np.uint8); np.add.at(x,(tr,d['unit_index'].astype(int),b),1); return x,d
for m in MICE:
    U=MICE[m]; Xt=raw_train(m); early=lambda x:np.concatenate([sq(x,0,3),sq(x,3,6)],-1); E=[];Tb=[]
    for s in range(4):
        y=early(Xt[s]); mu=y.mean((0,1)); r=(y-y.mean(1,keepdims=True)).reshape(-1,2*U); S=np.cov(r.T)*4/3; S=.95*S+.05*np.diag(np.diag(S)); L=np.linalg.cholesky(np.linalg.inv(S)); x,d=raw(f'/home/user/data/official/test/task3/{m}/session{s+1}.npz',U)
        e=early(x); E.append((e-e.mean(0))@L); Tb.append((y-mu)@L)
    def run(P,E,S_,lab):
        V={s:P[s].T@E[s] for s in S_}; pr=[(s,q) for s in S_ for q in S_ if q<s]; st=lambda pi:sum((V[s]*V[q][pi]).sum() for s,q in pr)/N/len(pr); nu=[st(rng.permutation(N)) for _ in range(200)]; r=st(np.arange(N)); print(m,lab,'similarity %.4f +- %.4f (null %.4f) z %.1f'%(r-np.mean(nu),np.std(nu),np.mean(nu),(r-np.mean(nu))/np.std(nu)),flush=True); return r
    import torch
    print(np.load(f'/home/user/work/exp_gpu/pred_{m}.npz')['b5_edges'],np.load(f'/home/user/work/exp_gpu/pred_{m}.npz')['b5_offset'])
    def post(S,a):
        L=torch.log_softmax(torch.tensor(S.astype(np.float32))*a,1)
        for _ in range(30): L=L-torch.logsumexp(L,0,keepdim=True); L=L-torch.logsumexp(L,1,keepdim=True)
        return L.exp().numpy()
    dec=np.load(f'/home/user/work/exp_dec/dl/final/C_final_{m}.npy',allow_pickle=False); decp=np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False); nr=np.load(f'/home/user/work/exp_nc/dl/N_real_{m}.npz',allow_pickle=False); np_=np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False)
    for lab,a,fp,fr in(('pipeline',.7,lambda s:np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz')['none'],lambda s:np.load(f'/home/user/work/exp_t3c/t3_{m}_{s+1}.npz')['LL']),('decoder',.8,lambda s:decp[{0:0,3:1}[s]],lambda s:dec[s]),('network',.6,lambda s:np_[f'T3r3_{s}_gaze'],lambda s:nr[f'T3_{s}_gaze'])):
        pr={s:post(fp(s),a) for s in(0,3)}; pt={s:post(fr(s),a) for s in range(4)}; print(m,lab,'sharpness proxy %.4f real %.4f'%(np.mean([p.max(1).mean() for p in pr.values()]),np.mean([pt[s].max(1).mean() for s in(0,3)])))
        TE={s:Tb[s][:,3]-Tb[s][:,3].mean(0) for s in(0,3)}; w=(pr[0]*pr[3]).sum(1).mean()-1/N; print(m,lab,'overlap of same-character rows (known in the reference) %.4f -> expected if same round every day %.4f, if rounds are mixed %.4f'%(w,w*{'mice1':1.93,'mice2':1.0}[m],w*{'mice1':.386,'mice2':.2}[m])); [run({a_:pr[a_] for a_ in(0,3)},{0:TE[0] if r==3 else Tb[0][:,r]-Tb[0][:,r].mean(0),3:TE[3] if r==3 else Tb[3][:,r]-Tb[3][:,r].mean(0)},(0,3),'  '+lab+' CONTROL early activity taken from repeat %d'%(r+1)) for r in(0,1)]; run(pr,TE,(0,3),'  '+lab+' REFERENCE days 1&4'); run({s:pt[s] for s in(0,3)},{s:E[s] for s in(0,3)},(0,3),'  '+lab+' REAL      days 1&4'); run(pt,E,(0,1,2,3),'  '+lab+' REAL all days')
