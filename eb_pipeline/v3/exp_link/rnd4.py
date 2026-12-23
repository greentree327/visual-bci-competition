"""Orders compared by ONE neutral test: evidence of the left-out recording from its 0-40 ms links only (no carry-over, no clock), normalised over all trials, and also normalised WITHIN the same round (so 'same time' alone earns nothing)."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N); NT=os.environ.get('NET','l3s1'); I=torch.arange(N)
SG={('mice2',4):1,('mice1',2):1,('mice1',1):-1,('mice1',4):-1,('mice2',2):-1,('mice1',3):1,('mice2',1):1,('mice2',3):1}
def norm(p):
    p=p.clone(); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    return p.clamp(max=.999)
z=np.load('jclk.npz'); X=torch.tensor(z['pos']).float(); PO=torch.log(3*torch.einsum('arw,brw->rab',X,X)+1e-4); gs=lambda l:l.view(N,4,N,4).sum((1,3))
def rounds(l,q,bal):
    m=q.view(N,4,5).sum(1).clamp(max=1); e=[]
    for r in range(5):
        w=q[:,r]; L=l
        if bal:
            v=torch.ones(n); W=w.sum()
            for _ in range(4): u=W/(l@(w*v)).clamp(min=1e-3); v=W/(l.T@(w*u)).clamp(min=1e-3)
            a=w*u; b=w*v
        else: a=b=w
        e.append(torch.log((1-m[:,r][:,None]*m[:,r]).clamp(min=0)+1e-3+gs((l*a[:,None])*b)))
    e=torch.stack(e); e[:,I,I]=0; return e
def soft(q,a): w=q.clamp(min=1e-6)**a; return w/w.sum(1,keepdim=True)
VA={'single':lambda s,j:s,'joint^.5':lambda s,j:soft(j,.5),'joint^.7':lambda s,j:soft(j,.7),'single^1.4':lambda s,j:soft(s,1.4),'half single half joint':lambda s,j:.5*s+.5*j,'(single x joint)^.5':lambda s,j:soft(s*j,.5)}
EV={x:{} for x in VA}; A0={};T0={};T1={}
for k in K:
    c=cum(load(*k)[0]); RHO=0.; l0=links(c,k[0],NT).float().exp_(); a=torch.log(.36+.04*gs(l0)); a.fill_diagonal_(0); T0[k]=a; qj=torch.tensor(z[f'g_{k[0]}_{k[1]}']).view(n,5,3).sum(2); T1[k]=torch.logsumexp(rounds(l0,qj,1),0)-np.log(5); del l0
    RHO=.6; l=links(c,k[0],NT).float().exp_(); a=torch.log(.36+.04*gs(l)); a.fill_diagonal_(0); A0[k]=a; qs=torch.tensor(np.load(f'clk1/clk_{k[0]}_{k[1]}.npy')).float().view(n,5,3).sum(2); qs=qs if SG[k]>0 else qs.flip(1)
    for x,f in VA.items(): EV[x][k]=rounds(l,f(qs,qj),1).to(torch.float16)
    del l
    print(k,f'{time.time()-t0:.0f}s',flush=True)
lm=lambda x:torch.logsumexp(x,0)-np.log(5); qp=torch.randperm(N,generator=torch.Generator().manual_seed(3)); S0=sum(A0.values()); base={}
def rep(lab,f,full):
    o=''
    for tn,TT_ in(('plain',T0),('within round',T1)):
        g=[];sc=0
        for k in K: P=norm(torch.sigmoid(f(k)+pri)); g.append(torch.log(1-P+P*TT_[k].exp()).sum(1)); sc+=torch.log(1-P+P*TT_[k][qp][:,qp].exp()).sum().item()
        g=[torch.stack(g[:4]),torch.stack(g[4:])]; base.setdefault(tn,g); o+=f' | {tn}: '+' '.join(f'{m} {x.sum():.0f} ({(x-y).sum():+.0f} +- {(x-y).std()*x.numel()**.5:.0f})' for m,x,y in zip(('mice1','mice2'),g,base[tn]))+f' scr {sc:.0f}'
    p=norm(torch.sigmoid(full+pri)); print(f'{lab:36s}',o,'| sum p^2 %.0f'%(p*p).sum().item(),flush=True)
rep('carry-over only',lambda k:S0-A0[k],S0)
for nm,E in EV.items():
    Js=sum(e.float() for e in E.values())
    for po in((0,) if 1 else (0,1)):
        J=Js+po*PO; rep(nm+(' + position' if po else ''),lambda k:lm(J-E[k].float()),lm(J))
