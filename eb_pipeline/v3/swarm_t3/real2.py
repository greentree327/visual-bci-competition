"""Real held-out Task 2 (session 4 of MOUSE unknown): present read-out formula vs joint formula (permutation of the four trials over rounds, both neighbours in the same round). args: mouse passes control"""
import os,sys; mm,IT,CT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); os.environ.update(NET='l3s1',RHO='.6',PV='.1',CK='single',TS='.8,.9',TB='0'); os.chdir('/home/user/work/exp_link'); sys.path[:0]=['/home/user/work/exp_link','/home/user/work/swarm/f']
import numpy as np,torch,time; import prepreal   # patched loader
from prepreal import *; _P=globals(); pm=mm; CUR=None; MEANS={}; NT='l3s1'; PV=.1; RHO=.6; TB=0.
s=open('/home/user/work/swarm/f/cutdefs.py').read(); exec(s[s.index("def late_ip("):s.index("def mul_ip(")]); torch.set_num_threads(1)
c=cum(load(mm,4)[0]); q_=np.random.default_rng(3).permutation(N); c=c[(4*q_[:,None]+np.arange(4)).ravel()]   # groups in random order; truth q_
l=links(c,mm,NT); torch.set_num_threads(1); del c; iv=np.argsort(q_); L=torch.empty(4*N,4*N,dtype=torch.float16)
for a in range(0,4*N,1024): L[a:a+1024]=l[a:a+1024].half()
del l; print('links',flush=True)
src=open('/home/user/work/swarm/f/sim2.py').read(); I_=torch.arange(N); n4=4*N; from bpr import *; import simj; t0=time.time()
W2={'mice1':(.438,.133,.365),'mice2':(.487,.193,.244)}[mm]; V=np.load(f'/dev/shm/f_V2_{mm}.npy'); C0=sum(w*torch.tensor(v).float() for w,v in zip(W2,V)); C0=(C0-C0.max(1,keepdim=True)[0])[torch.tensor(q_)]; del V
J=torch.tensor(np.load(f'/dev/shm/f_J_{mm}_4.npy'))
if CT: z=torch.tensor(np.random.default_rng(5).permutation(N)); J=J[:,z][:,:,z]
J[:,I_,I_]=-9; j=J.float(); del J; ls=torch.logsumexp(j,0); p=torch.sigmoid(ls-np.log(5)+np.log(5/N)); p.fill_diagonal_(0); p=norm5(p)
for r in range(5): j[r]=p*(j[r]-ls).exp()
Rr=j.half(); del j,p,ls; Q=simj.ckq((mm,4)).view(N,4,5)[torch.tensor(q_)].reshape(4*N,5); _s=src.index("def post(C)"); _e=src.index("TG=f'"); exec(src[_s:_e]); q1=q2=post(C0); tr_=torch.tensor(q_); ii=torch.tensor(iv)
def bal2():
    u,v=torch.ones(n4,5),torch.ones(n4,5); W=Q.sum(0)
    for _ in range(4): u=W/mv(L,Q*v).clamp(min=1e-3); v=W/mtv(L,Q*u).clamp(min=1e-3)
    return u,v
ub,vb=bal2()
def msgs(q):   # as sim2, with the per-round balance used by real10.readout
    for d in(0,1):
        for r in range(5):
            u,v=(ub,vb) if d==0 else (vb,ub); w=Q[:,r]*u[:,r]; R_=Rr[r].float() if d==0 else Rr[r].float().T; H=q@R_; o=torch.zeros(n4,N)
            for i in range(0,n4,1024):
                X=(L[:,i:i+1024].T if d==0 else L[i:i+1024]).float()*w*v[i:i+1024,r][:,None]; o[i:i+1024]=X.view(len(X),N,4).sum(2)@H
            o+=.2; yield d,r,o
for it in range(1,IT+1):
    a,b,s=both(q1)
    if it>1: s=both(q2)[2]
    np.save(f'/dev/shm/f_r2_{mm}_{CT}_{it}.npy',torch.stack([a,b,s])[:,ii].numpy()); q1=post(C0+a-a.max(1,keepdim=True)[0]+b-b.max(1,keepdim=True)[0]); q2=post(C0+s); import resource; print(mm,'ctl',CT,'pass',it,'posterior at truth/max: current formula %.3f/%.3f, joint %.3f/%.3f'%(q1[I_,tr_].mean(),q1.max(1)[0].mean(),q2[I_,tr_].mean(),q2.max(1)[0].mean()),'peak GB %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),f'{time.time()-t0:.0f}s',flush=True)
