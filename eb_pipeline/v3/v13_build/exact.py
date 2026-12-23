import sys,time,numpy as np,torch; sys.path.insert(0,'.'); import img9 as R; torch.set_num_threads(1); W,NW,LIM=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); KC=16; t0=time.time(); g=torch.tensor((np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32))
z=np.load('../v11/out_v10t3.npz',allow_pickle=False); Eo0,Ec0,opt=z['Eo'],z['Ec'],z['opt']; J=R.load_jobs('jobs9_t3.npz'); u=np.where((np.nan_to_num(Eo0-Ec0,nan=-9)>1)&(J['maxp']<.4))[0]; u=np.random.default_rng(0).permutation(u)[W::NW]; out=[]
for n,q in enumerate(np.array_split(u,len(u)//8)):
    if time.time()-t0>LIM: break
    w=J['w'][q][:,:KC]; w=w/w.sum(1,keepdims=True); X=g[torch.tensor(J['idx'][q][:,:KC].astype(int))]; a=(R.fscore_b(torch.tensor(opt[q].astype(np.float32)/255),X,25)*w).sum(1); b=(R.fscore_b(g[torch.tensor(J['crisp'][q].astype(int))],X,25)*w).sum(1); out.append(np.stack([q,a,b],1))
    if n%20==0: np.save(f'/dev/shm/ex_{W}.npy',np.concatenate(out)); print(W,n*8,'of',len(u),f'{time.time()-t0:.0f}s',flush=True)
np.save(f'/dev/shm/ex_{W}.npy',np.concatenate(out)); print(W,'finished',sum(map(len,out)),'of',len(u),flush=True)
