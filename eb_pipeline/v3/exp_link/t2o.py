"""Order evidence for Task 2 (session 4 held out: all its characters unknown; order from the other 7 recordings). Iterated: neighbours are known only through the current posterior. usage: t2o.py MOUSE"""
import sys; m=sys.argv[1]; sys.argv=['c2n.py',m]
exec(open('/home/user/work/exp_gaze/c2n.py').read().split("\nA={")[0]); torch.set_num_threads(4); N=2748; K=[(a,b_) for a in('mice1','mice2') for b_ in(1,2,3,4)]
ld=lambda k:torch.tensor(np.load(f'/home/user/work/exp_link/LRn_{k[0]}_{k[1]}.npy')); blk=lambda l:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3)) for i in range(0,N,687)])
S=sum(torch.log(.36+.04*blk(ld(k))) for k in K if k!=(m,4)); p=torch.sigmoid(S+np.log(5/N)); p.fill_diagonal_(0)
for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
l=ld((m,4)); F_=torch.stack([.2*l[4*a:4*a+4].float().clamp(max=12).exp().sum(0) for a in range(N)]); B_=torch.stack([.2*l[:,4*a:4*a+4].float().clamp(max=12).exp().sum(1) for a in range(N)]); del l  # [group y, trial]
perm=torch.randperm(N,generator=torch.Generator().manual_seed(0)); I_=torch.arange(N)
def ev(Q,p):  # Q[y,c]; returns R[x,c]
    r=0
    for M,pp in((F_,p/5),(B_,p.T/5)):
        X=torch.zeros(N,N)
        for k in range(4):
            Z=M[:,k::4].clone(); Z[I_,I_]=0; X+=torch.log(.2+(Z.T@Q)@pp)      # [x,a]@[a,c]
        r=(r,X) if not isinstance(r,int) else X
    return r
V=[g,H,N2]; b=None
def rep(lab,ms):
    global b
    C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
    print(m,f'{lab:26s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],flush=True); return C
post=lambda C:torch.tensor(np.asarray(DC.sinkhorn_posterior(C.numpy().astype(np.float32),T=1.0)),dtype=torch.float32)
C=rep('v9 blend',V); C1=C
for it in range(4):
    Q=post(C1); Q=Q/Q.sum(1,keepdim=True); a_,s_=ev(Q,p); a_,s_=c0(a_),c0(s_); C1=rep(f'+ order, round {it+1}',V+[a_,s_])
C2=rep('+ order + early',V+[a_,s_,F6]); Q0=torch.eye(N); x,y=ev(Q0,p); rep('(neighbours known: bound)',V+[c0(x),c0(y)]); x,y=ev(post(C),p[perm][:,perm]); rep('scrambled order',V+[c0(x),c0(y)]); np.savez(f'T2o_{m}.npz',C=C1.numpy().astype(np.float32))
