"""Order evidence for single unknown trials (Task 3 proxy = repeat 4 of sessions 1 and 4; its labels and its own trials are left out of the order estimate). usage: t3o.py mouse:session0 ..."""
import sys; QQ=sys.argv[1:]; sys.argv=['x']
exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0]); torch.set_num_threads(4); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; n4=4*N if 'N' in globals() else 10992; N=2748
ld=lambda m,s:torch.tensor(np.load(f'/home/user/work/exp_link/LRn_{m}_{s}.npy')); blk=lambda l,k=4:torch.cat([l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4)[:,:k,:,:k].sum((1,3)) for i in range(0,N,687)])
A={k:torch.log(.36+.04*blk(ld(*k))) for k in K}
for q in QQ:
    m,s=q.split(':'); s=int(s); l=ld(m,s+1); own=torch.log(1-.04*9+.04*blk(l,3)); S=sum(v for k,v in A.items() if k!=(m,s+1))+own; p=torch.sigmoid(S+np.log(5/N)); p.fill_diagonal_(0)
    for _ in range(8): p=p*(5/p.sum(1,keepdim=True)); p=p*(5/p.sum(0,keepdim=True))
    x=torch.arange(N)*4+3; F_=torch.stack([.4+.2*l[4*a:4*a+3][:,x].float().clamp(max=12).exp().sum(0) for a in range(N)]); B_=torch.stack([.4+.2*l[x][:,4*a:4*a+3].float().clamp(max=12).exp().sum(1) for a in range(N)])   # [char a, trial x]
    Rp=torch.log(F_.T@(p/5)); Rs=torch.log(B_.T@(p.T/5)); c0_=lambda t:t-t.max(1,keepdim=True)[0]; np.savez(f'/home/user/work/exp_link/R3_{m}_{s}.npz',Rp=Rp.numpy(),Rs=Rs.numpy())
    z=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz'); f=lambda a:c0(torch.tensor(np.asarray(a).astype(np.float32))); H_=f(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[{0:0,3:1}[s]]); Ng=f(np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False)[f'T3r3_{s}_gaze']); P1=f(z['g1s' if m=='mice1' else 'none']); b=None; V=[P1,H_,Ng]; pr=torch.randperm(N,generator=torch.Generator().manual_seed(0))
    for k,ms in {'v9':V,'order alone':[f(Rp+Rs)],'+ predecessor':V+[f(Rp)],'+ successor':V+[f(Rs)],'+ both':V+[f(Rp),f(Rs)],'+ sum':V+[f(Rp+Rs)],'+ scrambled':V+[f((Rp+Rs)[pr])]}.items():
        C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
        print(m,f's{s+1}',f'{k:14s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(y,3) for y in w.tolist()],flush=True)
