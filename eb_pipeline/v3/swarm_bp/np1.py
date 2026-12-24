"""Nonparametric clock per recording. Channels: linear drift score z (lowest between/within direction, fitted on training characters) and the counts of the strongest drifting units, each cut in levels; emission table p(level | time bin) free, smoothed over time; exact sum over trial->round and position. Labels (off block of mice2 s4) used for training characters only."""
from ck import *; from dirs import dirn; from bt import A,wA,wN,bt,OFF; from xr import KS,SG,cor
PM5=PM; WC=np.array(list(itertools.product(range(3),repeat=4))); IXk=[(3*PM5[:,k][:,None]+WC[:,k][None]).ravel() for k in range(4)]; miss=np.repeat(np.array([list(set(range(5))-set(p))[0] for p in PM5]),81); NC=len(miss)
R4=np.stack([PM5[:,k] for k in range(4)],1); W5=np.zeros((2,NC),np.float32)
for lab,w in((0,wN),(1,wA)):
    a=np.ones(NC)
    for k in range(4): r=IXk[k]//3; b=IXk[k]%3; a*=np.where(r==4,3*w[b],1)
    W5[lab]=a          # weight of a configuration given the label (missing round 5 -> 1)
LW5=np.log(W5+1e-12); RIk=[np.stack([(IXk[k]==t) for t in range(15)],1).astype(np.float32) for k in range(4)]
SP={('mice1',1):[63],('mice1',2):[120],('mice1',4):[120],('mice2',2):[58],('mice2',4):[56]}
def lev(v,nl,ref): q=np.unique(np.quantile(ref,np.arange(1,nl)/nl)); return np.searchsorted(q,v,side='left' if len(q)<nl-1 else 'right')
def E1(lp,lab=None):   # lp n,4,15 ; lab n (0/1) or None
    n=len(lp); g=np.zeros((n,4,15),np.float32); ll=np.zeros(n); LL=np.zeros((n,2))
    for i in range(0,n,250):
        l=lp[i:i+250].astype(np.float32); a=l[:,0][:,IXk[0]]+l[:,1][:,IXk[1]]+l[:,2][:,IXk[2]]+l[:,3][:,IXk[3]]; m=a.max(1,keepdims=True); a=np.exp(a-m); s0=a.sum(1); LL[i:i+250]=np.log(a@W5.T+1e-30)-np.log(s0)[:,None]; ll[i:i+250]=np.log(s0/NC)+m[:,0]
        if lab is not None: a*=W5[lab[i:i+250]]
        a/=a.sum(1,keepdims=True)
        for k in range(4): g[i:i+250,k]=a@RIk[k]
    return g,ll,LL
KSM=np.exp(-.5*((np.arange(15)[:,None]-np.arange(15))/1.)**2)
def table(L,g,nl,sm,ps=8.):   # L n,4 levels
    T=np.stack([g.reshape(-1,15)[L.ravel()==q].sum(0) for q in range(nl)]); k=np.exp(-.5*((np.arange(15)[:,None]-np.arange(15))/max(sm,1e-3))**2); T=T@k; T=T/T.sum(0)*g.reshape(-1,15).sum(0); f=T.sum(1,keepdims=True)/T.sum(); T=T+ps*f; return np.log(T/T.sum(0))-np.log(f)
def channels(k,a,use56=False,win=((0,250),),nl=14):
    x=raw(*k,win); 
    p=prior(*k,((0,250),),raw(*k,((0,250),))); 
    x=np.delete(x-p[:,None],SP.get(k,[]),2); d,_,_=dirn(x[a]); z=x@d; Ls=[(lev(z,nl,z[a]),nl)]; c=np.round(np.load(f'/dev/shm/g_{k[0]}_{k[1]}_0-250.npy')**2-.375).reshape(N,4,-1)
    for u in SP.get(k,[]):
        if k==('mice2',4) and not use56: continue
        v=c[...,u]; L=lev(v,8,v[a]) if u!=56 else np.digitize(v,[3,40,55,70,85]); Ls.append((L,int(L.max())+1))
    return Ls,x,z
def lpof(Ls,Ts,i): return sum(T.T[L[i]] if False else np.moveaxis(T[L[i]],-1,-1) for (L,_),T in zip(Ls,Ts))
def inits(z,a,old):
    r=(z.ravel().argsort().argsort()/z.size).reshape(z.shape); t=(np.arange(15)+.5)/15; o={}
    for nm,f in dict(up=t,down=1-t,peak=1-abs(2*t-1)**1.,late=np.where(t<.75,t/.75,(1-(t-.75)*2)),early=np.where(t>.25,(1-t)/.75,1-(.25-t)*2)).items():
        f=f.argsort().argsort()/15+.03; g=np.exp(-.5*((r[...,None]-f)/.25)**2); o[nm]=g/g.sum(2,keepdims=True)
    o['old']=old; return o
def em(Ls,g,a,lab,its=15,sm=1.):
    for i in range(its): Ts=[table(L[a],g,n,sm) for L,n in Ls]; g,ll,LL=E1(lpof(Ls,Ts,a),None if lab is None else lab[a]); 
    return Ts,g,ll.mean()+(0 if lab is None else LL[np.arange(len(a)),lab[a]].mean())
def score(LL,te): pA=A.mean(); z=np.log(pA*np.exp(LL[:,1])+(1-pA)*np.exp(LL[:,0])); l=np.where(A[te],LL[:,1],LL[:,0])-z; r=pA*np.exp(LL[:,1]-z); cl=(r*(LL[:,1]-z)+(1-r)*(LL[:,0]-z)).mean(); return 1000*l.mean(),1000*l.std()/len(te)**.5,1000*cl
if __name__=='__main__':
    t0=time.time(); lab=A.astype(int); K=[k for k in KS]
    for k in K:
        for f in(0,):
            a=np.where(FO!=f)[0]; te=np.where(FO==f)[0]; Ls,x,z=channels(k,a); g0=np.load(f'/home/user/work/exp_link/clk1/clk_{k[0]}_{k[1]}.npy').reshape(N,4,15); g0=g0/g0.sum(2,keepdims=True)
            for nm,g in inits(z,a,g0).items():
                Ts,_,tl=em(Ls,g[a],a,lab,8); ge,ll,LL=E1(lpof(Ls,Ts,te)); print(k,f'{nm:6s} train {tl:.4f} test ll {ll.mean():.4f} +- {ll.std()/len(te)**.5:.4f} info {info(ge):.3f} block gain %.0f +- %.0f claimed %.0f'%score(LL,te),f'{time.time()-t0:.0f}s',flush=True)
