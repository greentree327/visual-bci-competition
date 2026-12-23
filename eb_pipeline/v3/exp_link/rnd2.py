"""rnd.py with the JOINT clock: trial rounds from all recordings; a and b must also have the same position inside the round (counted once). Evidence test: recording k left out of the order; its own link evidence given round."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N); RHO=.6; NT=os.environ.get('NET','l3s1')
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=.999)
z=np.load('jclk.npz'); X=torch.tensor(z['pos']).float(); PO=torch.log(3*torch.einsum('arw,brw->rab',X,X)+1e-4); PO[:,torch.arange(N),torch.arange(N)]=0
E={};A0={}
for k in K:
    c=cum(load(*k)[0]); l=links(c,k[0],NT).float().exp_(); A0[k]=torch.log(.36+.04*l.view(N,4,N,4).sum((1,3))); q=torch.tensor(z[f'g_{k[0]}_{k[1]}']).view(4*N,5,3).sum(2); m=q.view(N,4,5).sum(1).clamp(max=1); e=[]
    for r in range(5): e.append(torch.log((1-m[:,r][:,None]*m[:,r]).clamp(min=0)+1e-3+((l*q[:,r][:,None])*q[:,r]).view(N,4,N,4).sum((1,3))))
    E[k]=torch.stack(e); E[k][:,torch.arange(N),torch.arange(N)]=0; A0[k].fill_diagonal_(0); del l,e
print('ready',f'{time.time()-t0:.0f}s',flush=True); qp=torch.randperm(N,generator=torch.Generator().manual_seed(3)); lm=lambda x:torch.logsumexp(x,0)-np.log(5); S0=sum(A0.values()); J=sum(E.values())+PO; R={}
def ev(S,W,e): P=norm(torch.sigmoid(S+pri)); g=lambda e:torch.log(1-P+P*(W*e.exp()).sum(0)).sum(1); return g(e),g(e[:,qp][:,:,qp]).sum().item()
one=torch.full((5,1,1),.2)
for k in K:
    a=A0[k][None]; R.setdefault('carry-over only',[]).append(ev(S0-A0[k],torch.ones(1,1,1),a)); Jo=J-E[k]; R.setdefault('joint clock, rounds',[]).append(ev(lm(Jo),torch.softmax(Jo,0),E[k])); R.setdefault('order from joint clock, plain test',[]).append(ev(lm(Jo),torch.ones(1,1,1),a)); R.setdefault('control: test rounds reversed',[]).append(ev(lm(Jo),torch.softmax(Jo,0),E[k].flip(0)))
for m,ix in(('mice1',range(4)),('mice2',range(4,8))):
    b=torch.cat([R['carry-over only'][i][0] for i in ix])
    for nm,v in R.items(): a=torch.cat([v[i][0] for i in ix]); d=a-b; print(m,f'{nm:36s} evidence {a.sum():8.1f} vs carry-over {d.sum():+7.1f} +- {d.std()*len(d)**.5:5.1f} per recording',[round(v[i][0].sum().item()) for i in ix],'scrambled %.0f'%sum(v[i][1] for i in ix),flush=True)
for nm,S in(('carry-over',S0),('joint rounds',lm(J))): P=torch.sigmoid(S+pri); P.fill_diagonal_(0); p=norm(P); print(nm,'links >.5/.9/.99/.999',[(P>t).sum().item() for t in(.5,.9,.99,.999)],'sum p^2 %.0f'%(p*p).sum().item())
