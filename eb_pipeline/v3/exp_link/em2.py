"""M-step on real boundaries, anchored to the surrogate model. Pairs for recording d are weighted with the order from the OTHER recordings (session 4 of the evaluated mouse never used). usage: em2.py MOUSE ; writes MA_{m}_k{kappa}.npz"""
import sys,numpy as np,torch; m=sys.argv[1]; sys.argv=['x',m]; exec(open('g3.py').read().split("if __name__")[0]); torch.set_num_threads(4); T=lambda q:torch.tensor(np.asarray(q,np.float32)); H1,EY=[0,2,5,10,20,40,80,130,190],[0,20,40]
K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; HO=[(a,4) for a in('mice1','mice2')]; n=4*N
G=C=Y=0;k=0
for p in parts:
    for t in(190,200,210): X,B=F(p,t,H1,-1),F(p,t,EY,1); X=(X-X.mean(0))/(X.std(0)+.05); B=(B-B.mean(0))/(B.std(0)+.05); G=G+X.T@X; C=C+X.T@B; Y=Y+B.T@B; k+=len(X)
del parts; gc.collect(); G,C,Y=G/k,C/k,Y/k
blk=lambda l:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,687)])
A={q:torch.log(.36+.04*blk(torch.tensor(np.load(f'LRn_{q[0]}_{q[1]}.npy')))) for q in K if q not in HO}; S=sum(A.values()); Gr=Cr=Yr=0;w_=0
for s in(1,2,3):
    q=(m,s); p=torch.sigmoid(S-A[q]+np.log(5/N)); p.fill_diagonal_(0); p=p*(5/p.sum(1,keepdim=True)).clamp(max=3); l=torch.tensor(np.load(f'LRn_{m}_{s}.npy')); I_=[];J_=[];P_=[]
    r=torch.cat([(l[i:i+916].float().exp()*.04*p[i//4:(i+916)//4].repeat_interleave(4,0).repeat_interleave(4,1)) for i in range(0,n,916)]); v=1/(r.sum(0)+.2); u=1/(r@v+.2); v=1/(r.T@u+.2)
    r=u[:,None]*r*v; i,j=torch.where(r>.3); P=r[i,j].numpy().astype(np.float64); del r,l; c=cum(load(m,s)[0]); X,B=F(c,250,H1,-1),F(c,0,EY,1); X=((X-X.mean(0))/(X.std(0)+.05))[i.numpy()]; B=((B-B.mean(0))/(B.std(0)+.05))[j.numpy()]; Gr=Gr+(X*P[:,None]).T@X; Cr=Cr+(X*P[:,None]).T@B; Yr=Yr+(B*P[:,None]).T@B; w_+=P.sum(); print(m,s,'trial pairs',len(P),'expected true %.0f'%P.sum(),flush=True)
def mk(ka,tag):  # ka = weight of the surrogate in units of trials
    g,c,y=ka*G+Gr,ka*C+Cr,ka*Y+Yr; tot=ka+w_; w=np.linalg.solve(g+tot*.12*np.eye(len(g)),c); R=(y-w.T@c-c.T@w+w.T@g@w)/tot; sh=lambda S:.9*S+.1*np.diag(np.diag(S)); np.savez(f'MA_{m}_{tag}.npz',w=w,iR=np.linalg.inv(sh(R)),iS=np.linalg.inv(sh(Y)),eh=H1,ey=EY)
Gr0,Cr0,Yr0,w0=Gr,Cr,Yr,w_; Gr=Cr=Yr=0;w_=0; mk(1.,'k0'); Gr,Cr,Yr,w_=Gr0,Cr0,Yr0,w0
for ka in(3e4,1e4,3e3): mk(ka,'k%d'%ka)
