"""Millisecond rules across a cut: per unit, joint table of (time since last spike, time to first spike) relative to independence. Learned inside trials on sessions 1-3, tested inside trials of session 4: does it add to the link network in picking the true continuation among all trials?"""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); N=2748; n=4*N; TS={'mice1':1.,'mice2':1.}; st=lambda z:(z-z.mean(0))/(z.std(0)+.05); E_=[0,1,2,3,4,6,9,14,22,40]; nb=len(E_); TR=range(60,211,10); TE=(120,160,200,210)
def onehot(c,t):   # n x U bin of last spike before t and first spike after t
    def b(sg):
        o=np.full((len(c),c.shape[1]),nb-1,np.int8)
        for i in range(nb-2,-1,-1): a,z=E_[i],E_[i+1]; k=(c[...,t-a]-c[...,t-z] if sg<0 else c[...,t+z]-c[...,t+a])>0; o[k]=i
        return o
    return b(-1),b(1)
def netQ(X,B,m,nm='l3s1'):
    z=np.load(f'MA_{m}.npz'); iR,iS=T(z['iR']),T(z['iS']); Un=UN[m]; nh,ny=X.shape[1]//Un,B.shape[1]//Un; ln=torch.nn.functional.linear; ge=torch.nn.functional.gelu; d=torch.load(f'{nm}_{m}.pt'); mlp=lambda p,x:ln(ge(ln(ge(ln(x,d[p+'.0.weight'],d[p+'.0.bias'])),d[p+'.3.weight'],d[p+'.3.bias'])),d[p+'.6.weight'],d[p+'.6.bias']); rt=lambda x,k:x.view(len(x),k,Un).mean(2)*3
    p=X@d['w']; u=mlp('f',torch.cat([X,rt(X,nh),p],1)); v=mlp('g',torch.cat([B,rt(B,ny)],1)); q=.5*(((B@iS)*B).sum(1)-((B@iR)*B).sum(1)); return d['a']*((p@iR)@B.T-.5*((p@iR)*p).sum(1)[:,None]+q)+u[:,:-1]@v[:,:-1].T/4+v[:,-1]
for m in('mice1','mice2'):
    U=UN[m]; J=np.zeros((U,nb,nb)); X0=np.zeros((U,nb,nb)); z=np.load(f'MA_{m}.npz'); eh,ey=list(z['eh']),list(z['ey'])
    for s in(1,2,3):
        c=cum(load(m,s)[0])
        for t in TR:
            a,b=onehot(c,t)
            for u in range(U): h=np.bincount(a[:,u].astype(int)*nb+b[:,u],minlength=nb*nb).reshape(nb,nb).astype(float); J[u]+=h; X0[u]+=np.outer(h.sum(1),h.sum(0))/n
    G=np.log((J.sum(0)+1)/(X0.sum(0)+1)); print(m,'all units, log ratio, rows = ms since last spike (0-1,1-2,2-3,3-4), columns = ms to first spike\n',G[:4,:5].round(2),flush=True)
    c=cum(load(m,4)[0]); 
    for K in(200,):
        R=J/(X0+1e-9); g=np.exp(G); Sh=np.log((J+K*g*0+20*g)/(X0+20)); W=T(Sh)                      # shrunk to the all-unit table
    res=[]
    for t in TE:
        a,b=onehot(c,t); oh=lambda x:torch.nn.functional.one_hot(torch.tensor(x.astype(np.int64)),nb).float(); A,Bh=oh(a),oh(b); Z=torch.einsum('nup,upq->nuq',A,W).reshape(n,-1)@Bh.reshape(n,-1).T
        X=st(T(F(c,t,eh,-1))); B=st(T(F(c,t,ey,1))); Q=netQ(X,B,m)
        sub=torch.arange(0,n,7)                                                                       # rows; competitors = all trials of OTHER characters + the true one
        def score(M):
            M=M[sub].clone(); L=M-0; ch=sub//4
            for r in range(4): 
                k=4*ch+r; keep=k!=sub; L[torch.arange(len(sub))[keep],k[keep]]=-1e9
            return (L[torch.arange(len(sub)),sub]-torch.logsumexp(L,1)).mean().item(),(L.argmax(1)==sub).float().mean().item()
        r={'network':score(.85*Q)}
        r['timing only']=score(Z)
        for w1 in(.7,.85):
            for w2 in(.3,.6,1.): r[f'network x{w1} + timing x{w2}']=score(w1*Q+w2*Z)
        res.append(r)
    for k in res[0]: print(m,f'{k:30s}',' '.join('t%d: %.3f (%.3f)'%(t,*r[k]) for t,r in zip(TE,res)),'| mean %.3f nats'%np.mean([r[k][0] for r in res]),flush=True)
print('chance',-np.log(n),f'{time.time()-t0:.0f}s')
