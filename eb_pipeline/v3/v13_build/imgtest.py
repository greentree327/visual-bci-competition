import sys,time,numpy as np,torch; sys.path.insert(0,'.'); import img9 as R; torch.set_num_threads(1); W=int(sys.argv[1]); G=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32); g=torch.tensor(G); J=R.load_jobs('jobs9_t3.npz'); P=np.concatenate([np.load(f'real_{m}_{s}.npz')['P'] for m in('mice1','mice2') for s in(1,2,3,4)]); sr=np.random.default_rng(5).choice(len(P),400,replace=False); assert (P[sr].argmax(1)==J['idx'][sr,0]).mean()>.95,'row order'; 
z=np.load('../v11/out_v10t3.npz',allow_pickle=False); has=np.nan_to_num(z['Eo'],nan=-9)>0; rows=np.random.default_rng(7).choice(np.where(J['maxp']<.4)[0],160,replace=False)[W::4]; t0=time.time(); out=[]
def ev(img,X,w): return (R.fscore_b(torch.tensor(np.asarray(img,np.float32)),X,40)*w).sum(1)
for q in np.array_split(rows,len(rows)//4):
    r=np.random.default_rng(int(q[0])); p=P[q]/P[q].sum(1,keepdims=True); cr=J['crisp'][q].astype(int); E=np.stack([r.choice(2748,48,p=a) for a in p]); XE=g[torch.tensor(E)]; we=np.full((len(q),48),1/48); o={}
    ix=np.argsort(-p,1); t=ix[:,:32]; w=np.take_along_axis(p,t,1); a=R.rows_b(G,t,w/w.sum(1,keepdims=True),cr)[0]; o['top 32']=ev(a.astype(np.float32)/255 if a.max()>1.5 else a,XE,we); t1=time.time()
    for nt in(12,6):
        h=ix[:,:nt]; wh=np.take_along_axis(p,h,1); tl=[]; 
        for k in range(len(q)): pt=p[k].copy(); pt[h[k]]=0; tl.append(np.random.default_rng(99+int(q[k])).choice(2748,32-nt,replace=False,p=pt/pt.sum()))
        wt=(1-wh.sum(1,keepdims=True))/(32-nt)*np.ones((len(q),32-nt)); a=R.rows_b(G,np.concatenate([h,np.stack(tl)],1),np.concatenate([wh,wt],1),cr)[0]; o[f'{nt} likely + {32-nt} sampled']=ev(a.astype(np.float32)/255 if a.max()>1.5 else a,XE,we)
    o['crisp']=ev(G[cr],XE,we); o['older image']=np.where(has[q],ev(z['opt'][q].astype(np.float32)/255,XE,we),np.nan); out.append(o)
np.savez(f'/dev/shm/it_{W}.npz',**{k:np.concatenate([x[k] for x in out]) for k in out[0]}); print(W,f'{time.time()-t0:.0f}s')
