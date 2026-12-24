"""args: mouse J-tag|gauss add(nats of extra order evidence per true cell) mu seed iters R"""
import sys,os; mm,tag,add,mu,seed,IT,R=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]); sys.argv=['x']
import numpy as np; sys.path[:0]=['/home/user/work/swarm/f','/home/user/work/exp_link']
import torch; from bpr import *; import simj; torch.set_num_threads(1); t0=time.time()
SGN=1; k=(mm,4); g=np.random.default_rng(1000+seed); GG=torch.Generator().manual_seed(seed+7); su=simj.plant(1); V=np.load(f'/dev/shm/f_V3_{mm}_4.npy')
W3={'mice1':(.293,.233,.498),'mice2':(.401,.243,.341)}[mm]; C0=sum(w*torch.tensor(v).float() for w,v in zip(W3,V)); C0=C0-C0.max(1,keepdim=True)[0]; del V; TG=f'{mm}_{tag}_{add:g}_{mu:g}_{R}'
if __name__=='__main__':
    J=torch.tensor(np.load(f'/dev/shm/f_S_{tag}.npy')) if tag!='none' else torch.zeros(5,N,N,dtype=torch.float16)
    if add>0:
        for r in range(5): x=torch.empty(N,N).normal_(-add,(2*add)**.5,generator=GG); x[I_,torch.tensor(su[r])]+=2*add; J[r]=(J[r].float()+x).clamp(-60,60).half()
    J[:,I_,I_]=-30
    Q=simj.ckq(k); tr=simj.slots(Q,g)   # item in round r; 4 = unknown trial (R=4). R=3: item 3 unknown, item 4 absent
    Q=Q.view(N,4,5)[:,:R].reshape(R*N,5); Q=Q/Q.sum(1,keepdim=True); n=R*N; chn=torch.arange(n)//R; gen=lambda sh:simj.gen(sh,mu,GG); Lk=torch.empty(n,n,dtype=torch.float16)
    for i_ in range(0,n,1024): Lk[i_:i_+1024]=gen((min(1024,n-i_),n)).half()
    F1=gen((n,N)).half(); F2=gen((n,N)).half(); T_=gen((N,N)); xx=lambda q:torch.tensor(g.normal(mu,(2*mu)**.5,q).astype(np.float32)); a=np.arange(N)

    for r in range(5):
        i,b=tr[:,r],su[r]; j=tr[b,r]; o=(i<R)&(j<R); Lk[R*a[o]+i[o],R*b[o]+j[o]]=xx(o.sum()).half(); o=(i<R)&(j==R); F1[R*a[o]+i[o],b[o]]=xx(o.sum()).half(); o=(i==R)&(j<R); F2[R*b[o]+j[o],a[o]]=xx(o.sum()).half(); o=(i==R)&(j==R); T_[a[o],b[o]]=xx(o.sum())
    for x in(Lk,F1,F2,T_): x.clamp_(max=11).exp_()
    Lk.view(N,R,N,R)[I_,:,I_,:]=0; T_[I_,I_]=0   # known i -> unknown trial of the same character: impossible, but identity unknown: handled by the matching
    import resource; print('peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True)
    D=dict(R=R,Lk=Lk,F1=F1,F2=F2,T=T_,clk=Q)
    A,B,AB=ours(D,J,su=su); np.save(f'/dev/shm/f_so_{TG}.npy',torch.stack([A,B,AB]).half().numpy()); del A,B,AB
    if IT>0: bp=BP(D,J,C0); bp.su=[torch.tensor(x) for x in su]
    for it in range(1,IT+1):
        S=bp.step(); st=bp.stat; print(TG,'BP it',it,'order seen here: sum p2/N %.3f, true mass %.3f; posterior at truth %.3f, max %.3f'%(np.mean([st[r][0] for r in range(5)])/N,np.mean([st[r][1] for r in range(5)]),bp.post[I_,I_].float().mean(),bp.post.float().max(1)[0].mean()),'peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),f'{time.time()-t0:.0f}s',flush=True)
    if IT>0: np.save(f'/dev/shm/f_sb_{TG}.npy',S.half().numpy())
