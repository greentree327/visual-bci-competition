# real-boundary test: evidence of recording d for links found by the OTHER recordings. A = 0-40 ms score, L = later-residual score. usage: r4.py MOUSE
import sys,time,numpy as np,torch; m=sys.argv[1]; sys.argv=['x',m]; exec(open('g3.py').read().split("if __name__")[0]); torch.set_num_threads(2); T=lambda q:torch.tensor(np.asarray(q,np.float32)); n=4*N
MA=fit([0,2,5,10,20,40,80,130,190],[0,20,40],(190,200,210),3e4,.1); full=[cum(load(m,s)[0]) for s in(1,2,3,4)]; del parts
def lin(M,c,tp,ty):   # U,V,c_pre,d_post with own standardisation
    w,iR,iS,_,eh,ey=M; X,B=F(c,tp,eh,-1),F(c,ty,ey,1); X=(X-X.mean(0))/(X.std(0)+.05); B=(B-B.mean(0))/(B.std(0)+.05); p=X@w; return p@iR,B,-.5*((p@iR)*p).sum(1),-.5*((B@iR)*B).sum(1)+.5*((B@iS)*B).sum(1)
S8=torch.tensor(np.load('S8.npy')); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]
def bal(Q):
    r=torch.zeros(n)
    for _ in range(4): k=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-k,1)
    return Q+r[:,None]-k+np.log(n)

res={}; TT=(.6,.8,1.,1.2); keep=.8 if len(sys.argv)<3 else 0
for s in range(4):
    d=K.index((m,s+1)); old=torch.log(.36+.04*n*torch.tensor(np.load(f'E_{m}_{s+1}.npy'))); C=S8-old; P=torch.sigmoid(C+np.log(5/N)); P.fill_diagonal_(0); a,b=torch.where(P>.5); w=P[a,b]; mt=lambda E:((torch.log(.36+.04*E[a,b])*w).sum()/w.sum()).item(); res.setdefault('old',[]).append(((old[a,b]*w).sum()/w.sum()).item())
    z=lin(MA,full[s],250,0); A=T(z[0])@T(z[1]).T+T(z[2])[:,None]+T(z[3])
    for t in TT:
        Q=bal(A*t); res.setdefault(t,[]).append(mt(torch.stack([Q[4*i:4*(i+1)].clamp(max=12).exp().view(4,N,4).sum((0,2)) for i in range(N)])))
        if t==keep: np.save(f'LRn_{m}_{s+1}.npy',Q.numpy().astype(np.float16))
        del Q
    print(m,s+1,'links',len(a),f'{time.time()-t0:.0f}s',flush=True)
for k,v in res.items(): print(m,k,'evidence %.3f |'%np.mean(v),np.round(v,2))
np.savez(f'MA_{m}.npz',w=MA[0],iR=MA[1],iS=MA[2],eh=MA[4],ey=MA[5])
