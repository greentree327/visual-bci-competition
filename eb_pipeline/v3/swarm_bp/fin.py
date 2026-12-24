"""Final per-recording clocks, 4-fold cross-fitted. Honest strength: held-out multi-information of the 4 repeats (log p(4 repeats)/prod p(repeat)), exactly 0 or below without time structure; converted to nats per trial with an ideal simulated clock."""
import np1; from np1 import *
lab=A.astype(int); t0=time.time(); rng=np.random.default_rng(11)
def simcurve():
    o=[]; P=PM5
    for s in(9.,.8,.6,.5,.45,.4,.35,.3,.25,.2,.15,.1):
        r=P[rng.integers(0,120,N)]; z=(r+rng.random((N,4)))/5+s*rng.normal(size=(N,4)); c=(np.arange(15)+.5)/15; lp=-.5*((z[...,None]-c)/s)**2; lp-=np.log(np.exp(lp).mean(2,keepdims=True)); g,ll,LL=E1(lp); q=g.reshape(N,4,5,3).sum(3); o.append((s,ll.mean(),np.log(5)+np.log(np.take_along_axis(q,r[...,None],2)+1e-12).mean()))
    return np.array(o)
SC=simcurve(); print('ideal clock: sigma, multi-information per character, nats per trial\n',SC.round(3).tolist(),flush=True); eq=lambda l:np.interp(l,np.maximum.accumulate(SC[:,1]),SC[:,2])
def run(k,spec=1,u56=False,shuf=0,uselab=1,nl=14):
    keep=dict(np1.SP); 
    if not spec: np1.SP.clear(); 
    if k==('mice2',4): np1.SP[k]=[56]      # unit 56 never inside z
    G=np.zeros((N,4,15),np.float32); ll=np.zeros(N); LL=np.zeros((N,2)); g0=np.load(f'/home/user/work/exp_link/clk1/clk_{k[0]}_{k[1]}.npy').reshape(N,4,15); g0=g0/g0.sum(2,keepdims=True); g0=g0 if SG[k]>0 else g0[:,:,::-1]
    pm=rng.permutation(4*N) if shuf else None
    for f in range(4):
        a=np.where(FO!=f)[0]; te=np.where(FO==f)[0]; Ls,x,z=channels(k,a,use56=u56,nl=nl)
        if shuf: Ls=[(L.reshape(-1)[pm].reshape(N,4),n) for L,n in Ls]; z=z.ravel()[pm].reshape(N,4)
        best=None; r=(z.ravel().argsort().argsort()/z.size).reshape(z.shape); c=(np.arange(15)+.5)/15; st=[g0]
        for sg in(1,-1): g=np.exp(-.5*((r[...,None]-c[::sg])/.25)**2); st.append(g/g.sum(2,keepdims=True))
        if u56:
            for i in range(3):
                g=st[i].copy(); g[OFF]=0; g[...,13:][OFF]=.45; g[...,12][OFF]=.1; st[i]=g
        al=[]
        for g in st: Ts,ga,tl=em(Ls,g[a],a,lab if uselab else None,14); al.append((tl,Ts,ga))
        # direction: follow the old clock unless the training labels prefer the other by > 3 nats in total
        ag=[(q[2]*(c*g0[a]).sum(2,keepdims=True)).sum((1,)).dot(c).sum()-0 for q in al]; cor_=[np.corrcoef((q[2]@c).ravel(),(g0[a]@c).ravel())[0,1] for q in al]; ok=[q for q,cc in zip(al,cor_) if cc>0] or al; b=max(ok,key=lambda q:q[0]); ot=max(al,key=lambda q:q[0]); 
        if (ot[0]-b[0])*len(a)>3: b=ot
        lq=lpof(Ls,b[1],te); g,l,LLt=E1(lq); l=l-np.log(np.exp(lq).mean(2)).sum(1); gl=E1(lpof(Ls,b[1],te),lab[te])[0] if uselab==2 else g; G[te]=gl; ll[te]=l; LL[te]=LLt
    np1.SP.clear(); np1.SP.update(keep); return G,ll,LL
if __name__=='__main__':
    for k in KS:
        old=np.load(f'/home/user/work/exp_link/clk1/clk_{k[0]}_{k[1]}.npy')
        for nm,kw in (('linear score only',dict(spec=0)),('+ unit channels',dict()),('  trials shuffled',dict(shuf=1)))+((('+ unit 56',dict(u56=True)),) if k==('mice2',4) else ()):
            if nm=='+ unit channels' and k not in SP: continue
            G,ll,LL=run(k,**kw); o=f'{k} {nm:18s} multi-info {ll.mean():.3f} +- {ll.std()/N**.5:.3f} -> honest nats/trial {eq(ll.mean()):.2f} (range {eq(ll.mean()-ll.std()/N**.5):.2f}-{eq(ll.mean()+ll.std()/N**.5):.2f}) claimed {info(G):.2f} old claimed {info(old):.2f}'+(' block gain %.1f +- %.1f claimed %.1f'%score(LL,np.arange(N)))
            if k==('mice2',4): q=G[OFF].reshape(-1,5,3).sum(2); o+=' | off trials log5+log q(r5) %.2f, old clock %.2f'%(np.log(5)+np.log(q[:,4]+1e-9).mean(),np.log(5)+np.log(old.reshape(N,4,5,3).sum(3)[OFF][:,4]+1e-9).mean())
            print(o,f'{time.time()-t0:.0f}s',flush=True)
            if 'shuffled' not in nm: np.save(f'/dev/shm/g_fin_{k[0]}_{k[1]}.npy',G)
