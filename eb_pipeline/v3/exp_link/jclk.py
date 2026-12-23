"""Joint session clock: every character has ONE position in each of the 5 rounds, shared by all recordings; in each recording its 4 repeats occupy 4 of the 5 rounds. EM over all recordings, curve parameters cross-fitted over characters.
Output jclk.npz: g_{rec} (4N x 15 posterior of round/position from all recordings), pos (N x 5 x 3)."""
import numpy as np,torch,itertools,time,sys; from data import *; torch.set_num_threads(4); torch.set_flush_denormal(True); N=2748; B=3; TT=15; t0=time.time(); K=[(m,s) for m in('mice1','mice2') for s in(1,2,3,4)]
SG={('mice2',4):1,('mice1',2):1,('mice1',1):-1,('mice1',4):-1,('mice2',2):-1,('mice1',3):1,('mice2',1):1,('mice2',3):1}
PM=torch.tensor(list(itertools.permutations(range(5),4))); WC=torch.tensor(list(itertools.product(range(B),repeat=5))); IX=torch.stack([3*PM[:,k][None]+WC[:,PM[:,k]] for k in range(4)],-1)   # [243,120,4] bins of the 4 repeats
tt=(torch.arange(TT)+.5)/TT; u=2*tt-1; LG=torch.stack([u,(3*u**2-1)/2,(5*u**3-3*u)/2],1); KK=int(sys.argv[1]) if len(sys.argv)>1 else 3; ITS=6; FO=3
E_=[]
for k in K: x=np.sqrt(cum(load(*k)[0])[...,250]+.375).astype(np.float32).reshape(N,4,-1); x=(x-x.mean((0,1)))/(x.std((0,1))+1e-3); E_.append(torch.tensor(x-x.mean(1,keepdims=True)))
def mstep(e,g,sk=.1):
    L=LG[:,:KK]; b=g@L; b=b-b.mean(1,keepdim=True); f=b.reshape(-1,KK); n=len(f); C=torch.linalg.solve(torch.einsum('nkt,ti,tj->ij',g,L,L)*.75+n*2e-3*torch.eye(KK),f.T@e.reshape(n,-1)); mu=L@C; mu=mu-mu.mean(0); r=(e-b@C).reshape(n,-1); S=r.T@r/(.75*n); return mu,(1-sk)*S+sk*torch.diag(torch.diag(S))
def estep(D,P,want=True):   # D: list of e per recording, P: parameters
    n=len(D[0]); G=[torch.empty(n,4,TT) for _ in D]; X=torch.empty(n,5,B); LL=torch.empty(n); pre=[]
    for e,(mu,S) in zip(D,P): h=mu@torch.linalg.inv(S); lp=e@h.T-.5*(h*mu).sum(1); sm=mu[IX].sum(2); pre.append((lp,.125*((sm@torch.linalg.inv(S))*sm).sum(-1)))
    for i in range(0,n,100):
        A=[]; tot=0
        for lp,bo in pre: l=lp[i:i+100]; a=l[:,0][:,IX[...,0]]+l[:,1][:,IX[...,1]]+l[:,2][:,IX[...,2]]+l[:,3][:,IX[...,3]]+bo; z=torch.logsumexp(a,2); tot=tot+z-np.log(120); A.append((a,z))
        ll=torch.logsumexp(tot,1); w=torch.exp(tot-ll[:,None]); LL[i:i+100]=ll-np.log(243)
        for r in range(5): X[i:i+100,r]=torch.stack([w[:,WC[:,r]==b].sum(1) for b in range(B)],1)
        for d,(a,z) in enumerate(A):
            p=(torch.exp(a-z[:,:,None])*w[:,:,None]).reshape(len(a),-1)
            for k in range(4): G[d][i:i+100,k]=torch.zeros(len(a),TT).index_add_(1,IX[...,k].reshape(-1),p)
    return G,X,LL
def qd(e,M): return -.5*torch.einsum('nki,ij,nkj->n',e,torch.linalg.inv(M),e)-1.5*torch.linalg.slogdet(M)[1]
fo=torch.tensor(np.random.default_rng(0).permutation(N)%FO); G0=[]
for k in K: g=torch.tensor(np.load(f'clk1/clk_{k[0]}_{k[1]}.npy')).view(N,4,TT); G0.append(g if SG[k]>0 else g.flip(2))
def shr(P,am): return [(mu*am,S+(1-am*am)*1.2*(mu.T@mu/TT)) for mu,S in P]
def amps(D,P,per,AM=(.3,.5,.7,.85)):   # not used for fitting
    return None
def run(KK_,its,tr,te,ams,rep=True):
    global KK; KK=KK_; D=[e[tr] for e in E_]; G=[g[tr] for g in G0]; Db=[e[te] for e in E_]; W=[torch.einsum('nki,nkj->ij',e,e)/(3*len(tr)) for e in D]; nul=[qd(e,.9*w+.1*torch.diag(torch.diag(w))) for e,w in zip(Db,W)]; best=None
    for it in range(its):
        P=[mstep(e,g) for e,g in zip(D,G)]; o=''
        for am in ams:
            Pb=shr(P,am); g,X,LL=estep(Db,Pb); L=LL+sum(qd(e,p[1])-n_ for e,p,n_ in zip(Db,Pb,nul)); o+=f' {am}: {L.mean():+.3f}'
            if best is None or L.mean()>best[0]: best=(L.mean().item(),g,X,it,am,P)
        print(f'curves {KK} step {it} held-out gain at strength',o,f'(+- {L.std()/len(te)**.5:.3f}) {time.time()-t0:.0f}s',flush=True)
        if it<its-1: G,X,LL=estep(D,shr(P,DAMP))
    return best
if __name__=='__main__':
    DAMP=.75; res={}
    for KK_ in(1,2,3): b=run(KK_,4,torch.where(fo!=0)[0],torch.where(fo==0)[0],(.45,.6,.75,.9)); res[KK_]=b; print('best',KK_,b[0],b[3],b[4],flush=True)
    K_=max(res,key=lambda q:res[q][0]); it_,am_=res[K_][3]+1,res[K_][4]; OG=[torch.empty(N,4,TT) for _ in K]; OX=torch.empty(N,5,B)
    for f in range(FO):
        te=torch.where(fo==f)[0]; b=res[K_] if f==0 else run(K_,it_,torch.where(fo!=f)[0],te,(am_,)); OX[te]=b[2]
        for d in range(8): OG[d][te]=b[1][d]
    print('position information per character-round %.3f'%(OX*torch.log(OX.clamp(min=1e-12)*B)).sum(-1).mean().item(),'round certainty',[round(g.view(N,4,5,B).sum(3).max(2)[0].mean().item(),2) for g in OG])
    np.savez('jclk.npz',pos=OX.numpy(),**{f'g_{k[0]}_{k[1]}':g.reshape(4*N,TT).numpy() for k,g in zip(K,OG)}); print('saved',f'{time.time()-t0:.0f}s')
