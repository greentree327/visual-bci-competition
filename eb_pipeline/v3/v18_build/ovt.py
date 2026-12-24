import numpy as np,torch,time,sys; import img9 as R; torch.set_num_threads(2); g=torch.tensor((np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32)); t0=time.time()
def ov(O,J,k): m=dict(zip(O['idx'][k].tolist(),(O['w'][k]/O['w'][k].sum()).tolist())); return sum(min(m.get(i,0),w) for i,w in zip(J['idx'][k].tolist(),(J['w'][k]/J['w'][k].sum()).tolist()))
z=np.load('../v11/out_v10t3.npz'); d=np.nan_to_num(z['Eo']-z['Ec'],nan=-9); opt=z['opt']; J=R.load_jobs('jobs9_t3.npz'); O=R.load_jobs('../v10/jobs9_t3.npz'); assert (z['sid']==J['sid']).all() and (O['sid']==J['sid']).all()
u=np.where((d>1)&(J['maxp']<.4))[0]; v=np.array([ov(O,J,k) for k in u]); np.savez('ov_t3.npz',u=u,v=v); mp=J['maxp'][u]; rg=np.random.default_rng(0)
for a,b in((.35,.45),(.45,.55),(.55,.65),(.65,.75),(.75,1)):
    q=np.where((v>=a)&(v<b))[0]; n=len(q); q=rg.permutation(q)[:64]; D=[]
    for c in np.array_split(u[q],8):
        k=np.stack([rg.choice(96,20,p=J['w'][i]/J['w'][i].sum()) for i in c]); X=g[torch.tensor(np.take_along_axis(J['idx'][c],k,1).astype(int))]; D.append((R.fscore_b(torch.tensor(opt[c].astype(np.float32)/255),X,25)-R.fscore_b(g[torch.tensor(J['crisp'][c].astype(int))],X,25)).mean(1))
    D=np.concatenate(D); lo=mp[q]<np.median(mp[q]); print(f'overlap {a}-{b}: {n} rows, grey minus character {D.mean():+.2f} +- {D.std()/len(D)**.5:.2f} | flat posterior {D[lo].mean():+.2f}, sharp {D[~lo].mean():+.2f}',f'{time.time()-t0:.0f}s',flush=True)
