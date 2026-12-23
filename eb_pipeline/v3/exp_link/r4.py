# real-boundary test: evidence of recording d for links found by the OTHER recordings. A = 0-40 ms score, L = later-residual score. usage: r4.py MOUSE
import sys,time,numpy as np,torch; m=sys.argv[1]; sys.argv=['x',m]; exec(open('g3.py').read().split("if __name__")[0]); torch.set_num_threads(2); T=lambda q:torch.tensor(np.asarray(q,np.float32)); n=4*N
MA=fit([0,2,5,10,20,40,80,130,190],[0,20,40],(190,200,210),3e4,.1); full=[cum(load(m,s)[0]) for s in(1,2,3,4)]; del parts
def lin(M,c,tp,ty):   # U,V,c_pre,d_post with own standardisation
    w,iR,iS,_,eh,ey=M; X,B=F(c,tp,eh,-1),F(c,ty,ey,1); X=(X-X.mean(0))/(X.std(0)+.05); B=(B-B.mean(0))/(B.std(0)+.05); p=X@w; return p@iR,B,-.5*((p@iR)*p).sum(1),-.5*((B@iR)*B).sum(1)+.5*((B@iS)*B).sum(1)
def Wn(a,b,k): Z=np.stack([(lambda v:(v-v.mean(0))/(v.std(0)+.05))(sq(c,a,b)) for c in full]); r=Z.reshape(4,N,4,-1); return (r-k*(r.sum((0,2),keepdims=True)-r)/15).reshape(Z.shape)
def late(cut,wins,hist):   # surrogate residual model
    X=np.concatenate([Wn(cut-b,cut-a,.9) for a,b in hist],-1).reshape(4*n,-1); Y=np.concatenate([Wn(cut+a,cut+b,.9) for a,b in wins],-1).reshape(4*n,-1); w=np.linalg.solve(X.T@X+1e4*np.eye(X.shape[1]),X.T@Y); r=Y-X@w; sh=lambda S:.9*S+.1*np.diag(np.diag(S)); return w,np.linalg.inv(sh(r.T@r/len(X))),np.linalg.inv(sh(Y.T@Y/len(X)))
hist=[(0,5),(5,10),(10,20),(20,40),(40,80),(80,120)]; wins=[(40,130)]; ML=late(120,wins,hist); XR=np.concatenate([Wn(250-b,250-a,.9) for a,b in hist],-1); YR=np.concatenate([Wn(a,b,.9) for a,b in wins],-1); YR2=Wn(130,250,.9)
def linL(s,Y): w,iR,iS=ML; p=XR[s]@w; return p@iR,Y[s],-.5*((p@iR)*p).sum(1),-.5*((Y[s]@iR)*Y[s]).sum(1)+.5*((Y[s]@iS)*Y[s]).sum(1)
S8=torch.tensor(np.load('S8.npy')); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]
def bal(Q):
    r=torch.zeros(n)
    for _ in range(4): k=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-k,1)
    return Q+r[:,None]-k+np.log(n)
if __name__=='__main__':
    res={}
    for s in range(4):
        d=K.index((m,s+1)); old=torch.log(.36+.04*n*torch.tensor(np.load(f'E_{m}_{s+1}.npy'))); C=S8-old; P=torch.sigmoid(C+np.log(5/N)); P.fill_diagonal_(0); a,b=torch.where(P>.5); w=P[a,b]; mt=lambda E:((torch.log(.36+.04*E[a,b])*w).sum()/w.sum()).item()
        ch=lambda L:L.clamp(max=12).exp().view(N,4,N,4).sum((1,3)); q=lambda z:T(z[0])@T(z[1]).T+T(z[2])[:,None]+T(z[3]); A,L,L2=q(lin(MA,full[s],250,0)),q(linL(s,YR)),q(linL(s,YR2)); res.setdefault('old network',[]).append(mt(torch.exp(old)*25-9)); 
        for t1,t2,t3 in((.4,0,0),(.6,0,0),(.8,0,0),(0,.3,0),(0,.6,0),(.6,.2,0),(.6,.4,0),(.6,.6,0),(.6,.3,.2),(.4,.3,0)): res.setdefault(f'A*{t1} L*{t2} L2*{t3}',[]).append(mt(ch(bal(A*t1+L*t2+L2*t3))))
        print(m,s+1,'links',len(a),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in res.items(): print(m,f'{k:26s} evidence on links from the other recordings: mean %.3f |'%np.mean(v),np.round(v,2))
