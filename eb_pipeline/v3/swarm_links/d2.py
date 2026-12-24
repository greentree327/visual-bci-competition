import sys; a=sys.argv; exec(open('cc.py').read().split("if __name__")[0]); m='mice1'; SS={s:S(m,s) for s in(1,2,4)}; K=12
A,B,sv=canon([SS[1],SS[2]],K); print('sv',sv.round(2)); s=SS[4]; u,v=proj(s,A,B); u,v=u.numpy(),v.numpy(); print('rho',rho(s,A,B).round(2)); h=s.wt>.8; i,j,r=s.i[h],s.j[h],s.rr[h]; print('sure pairs',h.sum())
c=lambda x,y:np.array([np.corrcoef(x[:,k],y[:,k])[0,1] for k in range(K)]).round(2); print('corr sure pairs',c(u[i],v[j])); g=np.random.default_rng(0); jj=j.copy()
for q in range(5): k=np.nonzero(r==q)[0]; jj[k]=j[g.permutation(k)]
print('same round random  ',c(u[i],v[jj])); print('reversed j->i',c(u[j],v[i])); print('same trial        ',c(u,v)); L=s.D[i,j]/10.; Ln=s.D[i,jj]/10.; print('present score sure',L.mean(),'random',Ln.mean()); nx=dict(zip(i,j)); 
for st in(2,3,4,6,10):
    p=[(x,y) for x in i for y in [x]]; e=i.copy(); 
    f=np.array([ (lambda z:z)(None) is None for _ in e]); cur=list(e); 
    for _ in range(st): cur=[nx.get(z) if z is not None else None for z in cur]
    k=[t for t,z in enumerate(cur) if z is not None]; print('steps',st,len(k),c(u[e[k]],v[[cur[t] for t in k]]))
X=np.concatenate([u[i]*v[j],],1); hi=(L>np.quantile(L,.5)); print('corr sure, high present',c(u[i][hi],v[j][hi]),'low',c(u[i][~hi],v[j][~hi]))
m0=np.abs(Ln-6)<99
