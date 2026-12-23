# em3 with character cross-fitting: G used for characters of half h is fitted on trials of the other half only. usage: em4.py full ITERS NF LAM
src=open('em3.py').read(); a,b=src.split("P=N+340; own="); exec(a); LAM=float(sys.argv[4]) if len(sys.argv)>4 else 300.; SHR=float(sys.argv[5]) if len(sys.argv)>5 else 0.
P=N+340; H=.8; hf=torch.tensor(rng.permutation(N)%2); cz=torch.arange(N)
for h in(0,1): q=torch.where(hf==h)[0]; cz[q]=q[torch.randperm(len(q))]
for m in MICE: D[m]['lam']=[torch.zeros(P),torch.zeros(P)]
for m in MICE: D[m]['G']=[D[m]['G'].clone(),D[m]['G'].clone()]      # index = half on which it is APPLIED
def B(d,h): b=d['ph']@d['G'][h]; return b-b[:N].mean(0)
def white(d,h):    # total covariance is I and contains g: noise = I - .75 cov(g). returns: projected predictions a=P b, hb, and the matrix for the per-trial constant
    b=B(d,h); C=.75*(b[:N].T@b[:N])/N; w,V=torch.linalg.eigh(C); k=w>1e-4; w=w[k].clamp(max=.85); V=V[:,k]; bv=b@V; pb=(bv*(w/(1-w)))@V.T+b; hb=.5*(pb*b).sum(1); return b,pb,hb,V,w
def ll(r,W):
    b,pb,hb,V,w=W; rv=r@V; return (r@pb.T-hb+(-.5*(rv**2*(w/(1-w))).sum(-1)-.5*torch.log(1-w).sum())[...,None]).clamp(max=14)
def blocks(d,s):
    out=torch.empty(N,P)
    for h in(0,1):
        W_=white(d,h); q=torch.where(hf==h)[0]
        for ix in q.split(229): l=ll(d['R'][s*N+ix],W_)+d['lam'][h]; out[ix]=torch.log(1-H+H*torch.exp(l).mean(1))
    return out
pr0=5/P; mk=lambda s:torch.sigmoid(s+np.log(pr0))+.2*pr0
for it in range(IT+1):
    t=time.time(); E={m:torch.stack([blocks(D[m],s) for s in range(4)]) for m in MICE}; tot={m:E[m].sum(0) for m in MICE}; new={}; accs={}
    for m in MICE:
        o=[q for q in MICE if q!=m][0]; d=D[m]; acc=[[torch.zeros_like(d['G'][0]),torch.zeros(P)] for _ in(0,1)]; rs=np.zeros((6,16*N//4)); mp=0; hist=[]
        for h in(0,1):
            W_=white(d,h); q0=torch.where(hf==h)[0]
            for s in range(4):
                dn=tot[m]-E[m][s]; PR=[dn,dn+tot[o],tot[o]]
                for ix in q0.split(229):
                    r=d['R'][s*N+ix]; l=ll(r,W_)+d['lam'][h]; n=torch.arange(len(ix)); l[n,:,ix]=-20.; base=torch.logsumexp(l,2)-np.log(P)
                    for k,v in enumerate(PR):
                        for j,q in enumerate((ix,cz[ix])): w=mk(v[q]); w[n,ix]=0; w=w/w.sum(1,keepdim=True); rs[2*k+j,s*N+ix.numpy()]=(torch.logsumexp(l+torch.log(w+1e-12)[:,None],2)-base).mean(1).numpy()
                    w=mk(PR[1][ix]); w[n,ix]=0; q=torch.softmax(l+torch.log(w/w.sum(1,keepdim=True)+1e-12)[:,None],2); A=acc[1-h]; A[0]+=(q@d['ph']).reshape(-1,d['ph'].shape[1]).T@r.reshape(-1,r.shape[-1]); A[1]+=q.sum((0,1)); mp+=q.max(2).values.sum().item()
        accs[m]=[acc[1][1],acc[0][1]]; new[m]=[torch.linalg.solve((d['ph']*Q[:,None]).T@d['ph']+LAM*torch.eye(d['ph'].shape[1]),A) for A,Q in acc]; g=lambda k:(lambda x:'%.4f (z %.1f)'%(x.mean(),x.mean()/x.std()*N**.5))((rs[2*k]-rs[2*k+1]).reshape(4,N).mean(0))
        print(it,m,'|g|^2 %.3f'%(B(d,0)[:N]**2).sum(1).mean(),'| real minus scrambled, nats per trial: own days',g(0),'| +other mouse',g(1),'| other mouse only',g(2),'| real level %.4f'%rs[2].mean(),'| max post %.3f'%(mp/16/N),'%.0fs'%(time.time()-t),flush=True)
    for m in MICE:
        D[m]['G']=new[m]
        for h in(0,1):
            Q=accs[m][h]; tg=torch.cat([Q[:N].mean().expand(N),Q[N:].mean().expand(P-N)]); x=D[m]['lam'][h]+.7*torch.log((tg+.02*tg.mean())/(Q+.02*tg.mean())); D[m]['lam'][h]=(x-torch.logsumexp(x,0)+np.log(P)).clamp(-6,3)
torch.save(dict(it=IT,tot=tot,G={m:D[m]['G'] for m in MICE},hf=hf),(sys.argv[6] if len(sys.argv)>6 else 'em5.pt'))
