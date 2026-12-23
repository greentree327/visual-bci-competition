# em3 with character cross-fitting: G used for characters of half h is fitted on trials of the other half only. usage: em4.py full ITERS NF LAM
src=open('em3.py').read(); a,b=src.split("P=N+340; own="); exec(a); LAM=float(sys.argv[4]) if len(sys.argv)>4 else 300.; SHR=float(sys.argv[5]) if len(sys.argv)>5 else 0.
P=N+340; H=.8; hf=torch.tensor(rng.permutation(N)%2); cz=torch.arange(N)
for h in(0,1): q=torch.where(hf==h)[0]; cz[q]=q[torch.randperm(len(q))]
for m in MICE: D[m]['G']=[D[m]['G'].clone(),D[m]['G'].clone()]      # index = half on which it is APPLIED
def B(d,h): b=d['ph']@d['G'][h]; return b-b[:N].mean(0)
def blocks(d,s):
    out=torch.empty(N,P)
    for h in(0,1):
        b=B(d,h); hb=.5*(b**2).sum(1); q=torch.where(hf==h)[0]
        for ix in q.split(229): l=(d['R'][s*N+ix]@b.T-hb).clamp(max=12); out[ix]=torch.log(1-H+H*torch.exp(l).mean(1))
    return out
pr0=5/P; mk=lambda s:torch.sigmoid(s+np.log(pr0))+.2*pr0
for it in range(IT+1):
    t=time.time(); E={m:torch.stack([blocks(D[m],s) for s in range(4)]) for m in MICE}; tot={m:E[m].sum(0) for m in MICE}; new={}
    for m in MICE:
        o=[q for q in MICE if q!=m][0]; d=D[m]; acc=[[torch.zeros_like(d['G'][0]),torch.zeros(P)] for _ in(0,1)]; rs=np.zeros((6,16*N//4)); mp=0; hist=[]
        for h in(0,1):
            b=B(d,h); hb=.5*(b**2).sum(1); q0=torch.where(hf==h)[0]
            for s in range(4):
                dn=tot[m]-E[m][s]; PR=[dn,dn+tot[o],tot[o]]
                for ix in q0.split(229):
                    r=d['R'][s*N+ix]; l=(r@b.T-hb).clamp(max=12); n=torch.arange(len(ix)); l[n,:,ix]=-20.; base=torch.logsumexp(l,2)-np.log(P)
                    for k,v in enumerate(PR):
                        for j,q in enumerate((ix,cz[ix])): w=mk(v[q]); w[n,ix]=0; w=w/w.sum(1,keepdim=True); rs[2*k+j,s*N+ix.numpy()]=(torch.logsumexp(l+torch.log(w+1e-12)[:,None],2)-base).mean(1).numpy()
                    w=mk(PR[1][ix]); w[n,ix]=0; q=torch.softmax(l+torch.log(w/w.sum(1,keepdim=True)+1e-12)[:,None],2); A=acc[1-h]; A[0]+=(q@d['ph']).reshape(-1,d['ph'].shape[1]).T@r.reshape(-1,r.shape[-1]); A[1]+=q.sum((0,1)); mp+=q.max(2).values.sum().item()
        new[m]=[torch.linalg.solve((d['ph']*Q[:,None]).T@d['ph']+LAM*torch.eye(d['ph'].shape[1]),A) for A,Q in acc]; g=lambda k:(lambda x:'%.4f (z %.1f)'%(x.mean(),x.mean()/x.std()*N**.5))((rs[2*k]-rs[2*k+1]).reshape(4,N).mean(0))
        print(it,m,'|g|^2 %.3f'%(B(d,0)[:N]**2).sum(1).mean(),'| real minus scrambled, nats per trial: own days',g(0),'| +other mouse',g(1),'| other mouse only',g(2),'| real level %.4f'%rs[2].mean(),'| max post %.3f'%(mp/16/N),'%.0fs'%(time.time()-t),flush=True)
    for m in MICE: D[m]['G']=new[m]
torch.save(dict(tot=tot,G={m:D[m]['G'] for m in MICE},hf=hf),'em4.pt')
