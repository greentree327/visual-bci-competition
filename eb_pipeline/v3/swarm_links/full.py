"""New link file for a held-out session: old int8 file + learned term, renormalised. usage: full.py MOUSE TEST TRAIN,.. CFG OLD.npy OUT.npy
Low memory: row blocks; own-character entries (<= -12) are kept. Only the 4N x 4N known-trial block is written (int8, log LR x10), enough for t2id.py."""
import sys; exec(open('/home/user/work/swarm/i/bl.py').read().split("\nif __name__")[0]); m,te,tr=sys.argv[1],int(sys.argv[2]),[int(x) for x in sys.argv[3].split(',')]; cfg=[float(x) for x in sys.argv[4].split(',')]; old,out=sys.argv[5:7]
SS={s:load_s(m,s) for s in tr+[te]}; base=ev(None,*SS[te]); net,o=train(m,[SS[s] for s in tr],[SS[te]],cfg); P(m,'TEST session',te,'present %.4f, gain half-way %.4f end %.4f'%(base,o[0][0]-base,o[1][0]-base),'a %.3f c'%net.a.item(),net.c.tolist())
torch.save({'net':net.state_dict(),'cfg':cfg,'train':tr},H+f'net_{m}_{te}.pt'); n=4*N; x,y=SS[te][0].xt,SS[te][0].yt; del SS
with torch.no_grad(): L,R_,r0,k0=net.uv(x,y)
D=np.load(old,mmap_mode='r'); a=net.a.item(); r=torch.zeros(n); k=torch.zeros(n); Rt=R_.T.contiguous(); BLK=687
def rows(i): d=np.asarray(D[i:i+BLK,:n]); z=torch.tensor(d.astype(np.float32)/10); bad=z<=-12; z=a*z+L[i:i+BLK]@Rt+r0[i:i+BLK,None]+k0; z[bad]=-40; return z
with torch.no_grad():
    for it in range(3):   # row and column normalisation, mean LR = 1
        ks=torch.full((n,),-1e9)
        for i in range(0,n,BLK): ks=torch.logaddexp(ks,torch.logsumexp(rows(i)+r[i:i+BLK,None],0))
        k=-(ks-np.log(n))
        for i in range(0,n,BLK): r[i:i+BLK]=-(torch.logsumexp(rows(i)+k,1)-np.log(n))
    O=np.lib.format.open_memmap(out,'w+',np.int8,(n,n))
    for i in range(0,n,BLK): O[i:i+BLK]=((rows(i)+r[i:i+BLK,None]+k).clamp(max=12)*10).round().clamp(-127,127).to(torch.int8).numpy()
O.flush(); P('written',out)
# order evidence of the held-out session, old and new links, true and permuted order
for nm,sh in(('order',None),('order, characters permuted',1)):
    q=order(f'ord_{m}_{te}.npz',sh)
    for lab,Z in(('old',D),('new',O)): w,e0,e1,_=rounds(q,blocks(Z,q[1],q[2]),clk(m,te,CKK)); P(nm,lab,'evidence, clock-only rounds %.0f, refined %.0f'%(e0.sum(),e1.sum()))
