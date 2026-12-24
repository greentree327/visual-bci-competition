"""Session-5 identities from an order that did NOT use this session, then its link file renamed to characters. usage: s5up.py MOUSE RAW R.f4|none OUT.npy [passes]"""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC, idread; from scipy.optimize import linear_sum_assignment
m,raw,rf,out=sys.argv[1:5]; NP=int(sys.argv[5]) if len(sys.argv)>5 else 3; N=2748; L0=np.log(np.load(f'/dev/shm/b_v9_{m}.npz')['P']+1e-12).astype(np.float32); sg={'mice1':-1,'mice2':1}[m]; ck=np.concatenate([np.load(raw+'.clk.npy')[:,:,::sg],np.zeros((N,1,5),np.float32)],1).astype(np.float32)
sink=lambda C:(lambda P:P/P.sum(1,keepdims=True))(np.asarray(DC.sinkhorn_posterior(C.astype(np.float32),T=1.0))); D=np.load(raw,mmap_mode='r'); P=sink(L0); print(m,'mean max posterior %.3f'%P.max(1).mean(),flush=True)
if rf!='none':
    Rr=np.fromfile(rf,np.float32).reshape(5,N,N); [np.fill_diagonal(r,0) for r in Rr]; X=np.array(D[:4*N,:4*N]); W=(.95,.71) if m=='mice1' else (.9,.7); ck=ck*0 if m=='mice2' else ck
    for it in range(NP): E,Q=idread.evidence(X,Rr,P,ck,refine=1); P1=sink(W[0]*L0+W[1]*(E-E.max(1,keepdims=True))); print('pass',it+1,'mean max posterior %.3f changed top1 %.3f round certainty %.2f'%(P1.max(1).mean(),(P1.argmax(1)!=P.argmax(1)).mean(),Q.max(1).mean()),flush=True); P=P1
    del X,Rr
np.savez(out+'.P.npz',P=P.astype(np.float32)); g,ch=linear_sum_assignment(-np.log(P.astype(np.float64)+1e-9)); go=np.empty(N,int); go[ch]=g; cf=P[go,np.arange(N)].astype(np.float32); w=np.repeat(cf,4); o=(4*go[:,None]+np.arange(4)).ravel(); O=np.lib.format.open_memmap(out,'w+',np.int8,(5*N,5*N)); LT=np.exp(np.arange(-128,128)/10.).astype(np.float32)
for i in range(0,4*N,916): x=LT[D[o[i:i+916]][:,o].astype(np.int16)+128]; O[i:i+916,:4*N]=np.clip(np.round(10*np.log(1+w[i:i+916,None]*w*(x-1)+1e-4)),-127,127).astype(np.int8)
O.flush(); np.save(out+'.clk.npy',np.load(raw+'.clk.npy')[go]); np.save(out+'.go.npy',go); print('written, mean confidence %.3f'%cf.mean(),flush=True)
