"""Links per ROUND. The order is the same in all recordings, so a link a->b belongs to the same round everywhere. E_d[r][a,b] = evidence of recording d for 'a directly before b in round r' from trial links x session clock.
S = log mean_r prod_d E_d(r) instead of sum_d log mean_r E_d(r). Clock direction per recording is unknown: aligned greedily on evidence."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N); RHO=.6; NT=os.environ.get('NET','l3s1')
_late=late
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=.999)
CL={k:torch.tensor(np.load(f'clk_{k[0]}_{k[1]}.npy')).float() for k in K}
def late(c,mm): Z=_late(c,mm); return Z+torch.log(CUR@CUR.T*CUR.shape[1]+1e-3) if CLK else Z
E={};A0={};A1={}
for k in K:
    c=cum(load(*k)[0]); CUR=CL[k]; CLK=0; l=links(c,k[0],NT).float().exp_(); A0[k]=torch.log(.36+.04*l.view(N,4,N,4).sum((1,3))); del l
    CLK=1; Zt=links(c,k[0],NT).float().exp_(); T_=CUR.shape[1]; C=(CUR@CUR.T*T_+1e-3); A1[k]=torch.log(.36+.04*Zt.view(N,4,N,4).sum((1,3))); Zt/=C; q=CUR.view(N,4,5,-1).sum(3).sum(1).clamp(max=1); e=[]
    for r in range(5):
        G=CUR.view(4*N,5,-1)[:,r]; e.append(((1-q[:,r][:,None]*q[:,r])+.04*5*T_*(Zt*(G@G.T)).view(N,4,N,4).sum((1,3))).to(torch.float32))
    E[k]=torch.log(torch.stack(e)); E[k][:,torch.arange(N),torch.arange(N)]=0; A0[k].fill_diagonal_(0);A1[k].fill_diagonal_(0); del Zt,C,e; print(k,f'{time.time()-t0:.0f}s',flush=True)
qp=torch.randperm(N,generator=torch.Generator().manual_seed(3)); lm=lambda x:torch.logsumexp(x,0)-np.log(5)
def evA(S,a): P=norm(torch.sigmoid(S+pri)); g=lambda a:torch.log(1-P+P*a.exp()).sum(1); return g(a),g(a[qp][:,qp]).sum().item()
def evR(J,e,flip=False):   # J: 5,N,N joint log evidence of the other recordings
    S=lm(J); P=norm(torch.sigmoid(S+pri)); W=torch.softmax(J,0); g=lambda e:torch.log(1-P+P*(W*e.exp()).sum(0)).sum(1); return g(e),g(e[:,qp][:,:,qp]).sum().item()
fl=lambda e,s:e if s>0 else e.flip(0)
order=[('mice2',4),('mice1',2),('mice1',1),('mice1',4),('mice2',2),('mice1',3),('mice2',1),('mice2',3)]; J=E[order[0]].clone(); sg={order[0]:1}
for k in order[1:]:
    # choose the direction with the higher joint evidence on links believed from all recordings
    P=norm(torch.sigmoid(sum(A1.values())+pri)); v=[(P*(torch.logsumexp(J+fl(E[k],s),0)-np.log(5)-lm(J)-lm(E[k]))).sum().item() for s in(1,-1)]; sg[k]=1 if v[0]>=v[1] else -1; J=J+fl(E[k],sg[k]); print('direction',k,sg[k],'coupling evidence same %.1f reversed %.1f'%tuple(v),flush=True)
R={}
for k in K:
    e=fl(E[k],sg[k]); Jo=J-e; R.setdefault('carry-over only',[]).append(evA(sum(A0.values())-A0[k],A0[k])); R.setdefault('+ clock on pairs',[]).append(evA(sum(A1.values())-A1[k],A1[k])); R.setdefault('+ same round everywhere',[]).append(evR(Jo,e)); R.setdefault('control: test clock reversed',[]).append(evR(Jo,e.flip(0)))
    H=e[torch.randperm(5,generator=torch.Generator().manual_seed(11))]; R.setdefault('control: rounds permuted',[]).append(evR(Jo,H))
for m,ix in(('mice1',range(4)),('mice2',range(4,8))):
    b=torch.cat([R['carry-over only'][i][0] for i in ix])
    for nm,v in R.items(): a=torch.cat([v[i][0] for i in ix]); d=a-b; print(m,f'{nm:30s} evidence {a.sum():8.1f} vs carry-over {d.sum():+7.1f} +- {d.std()*len(d)**.5:5.1f} per recording',[round(v[i][0].sum().item()) for i in ix],'scrambled %.0f'%sum(v[i][1] for i in ix),flush=True)
for nm,S in(('carry-over',sum(A0.values())),('+clock',sum(A1.values())),('+rounds',lm(J))): P=torch.sigmoid(S+pri); P.fill_diagonal_(0); p=norm(P); print(nm,'links >.5/.9/.99',[(P>t).sum().item() for t in(.5,.9,.99)],'sum p^2 %.0f'%(p*p).sum().item())
