import numpy as np,sys; sys.path.insert(0,'.'); import img9 as R
J=R.load_jobs('jobs9_t3.npz'); a=np.load('r_t3.npz'); b=np.load('r_t3x.npz'); g=lambda z:np.nan_to_num(z['Eo']-z['Ec'],nan=-9)>1; ga,gb=g(a),g(b)
rows=np.random.default_rng(7).choice(np.where(J['maxp']<.4)[0],160,replace=False); R4=[];D={}
for w in range(4):
    r=rows[w::4]; R4.append(np.concatenate(np.array_split(r,len(r)//4))); z=np.load(f'/dev/shm/it_{w}.npz')
    for k in z.files: D.setdefault(k,[]).append(z[k])
r=np.concatenate(R4); D={k:np.concatenate(v) for k,v in D.items()}; old=np.nan_to_num(D['older image'],nan=0); has=~np.isnan(D['older image'])
for n,gg in(('v14 choice',ga),('exact choice',gb)):
    c=np.where(gg[r]&has,old,D['crisp']); d=D['top 32']-c; print(n,'%.2f'%c.mean(),'fresh minus this %+.2f +- %.2f'%(d.mean(),d.std()/len(d)**.5),'| where grey now %+.2f, where crisp now %+.2f'%(d[gg[r]].mean(),d[~gg[r]].mean()))
n=len(J['sid']); lo=(J['maxp']<.4).sum(); print('rows',n,'to render',lo,'crisp now',((J['maxp']<.4)&~gb).sum(),'leaderboard per +1 on those rows %.3f'%(lo/n/3))
