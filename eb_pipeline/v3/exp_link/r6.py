# real-boundary test: evidence of recording d for links found by the OTHER recordings. A = 0-40 ms score, L = later-residual score. usage: r4.py MOUSE
import sys,time,numpy as np,torch; m=sys.argv[1]; sys.argv=['x',m]; exec(open('g3.py').read().split("if __name__")[0]); torch.set_num_threads(2); T=lambda q:torch.tensor(np.asarray(q,np.float32)); n=4*N
H1=[0,2,5,10,20,40,80,130,190]; MO={}
for nm,ey,cuts in(('40',[0,20,40],(190,200,210)),('50',[0,25,50],(190,195,200)),('60',[0,20,40,60],(190,)),('60b',[0,30,60],(190,)),('40s',[0,40],(190,200,210))): MO[nm]=fit(H1,ey,cuts,3e4,.1)
full=[cum(load(m,s)[0]) for s in(1,2,3,4)]; del parts; gc.collect()
def lin(M,c,tp,ty):   # U,V,c_pre,d_post with own standardisation
    w,iR,iS,_,eh,ey=M; X,B=F(c,tp,eh,-1),F(c,ty,ey,1); X=(X-X.mean(0))/(X.std(0)+.05); B=(B-B.mean(0))/(B.std(0)+.05); p=X@w; return p@iR,B,-.5*((p@iR)*p).sum(1),-.5*((B@iR)*B).sum(1)+.5*((B@iS)*B).sum(1)
S8=torch.tensor(np.load('S8n.npy')); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]
def bal(Q):
    r=torch.zeros(n)
    for _ in range(4): k=torch.logsumexp(Q+r[:,None],0); r=-torch.logsumexp(Q-k,1)
    return Q+r[:,None]-k+np.log(n)


import data as DD
ck=torch.load(f'l2_{m}.pt',weights_only=False); w_=ck['net']; ln=torch.nn.functional.linear; tower=lambda p,x:ln(torch.nn.functional.gelu(ln(x,w_[p+'.1.weight'],w_[p+'.1.bias'])),w_[p+'.4.weight'],w_[p+'.4.bias'])
def net(s):
    DD.PRE[:]=[0,2,5,10,20,40,80,130,190]; DD.POST[:]=[0,2,5,10,20,40]; a,b=pre(full[s],250),post(full[s],0); a,b=T((a-a.mean(0))/ck['S1'][s+1]),T((b-b.mean(0))/ck['S2'][s+1]); p,q=a@w_['PW'],b@w_['PL']; u,v=tower('f',a),tower('g',b)
    return p@q.T+u[:,:-1]@v[:,:-1].T/8-.5*(p**2).sum(1)[:,None]-.5*((b@ck['K0'])*b).sum(1)+v[:,-1]
res={}; sel=(1,3) if m=='mice1' else (0,2)
for s in sel:
    d=K.index((m,s+1)); l=torch.tensor(np.load(f'LRn_{m}_{s+1}.npy')); old=torch.cat([torch.log(.36+.04*l[4*i:4*(i+687)].float().clamp(max=12).exp().view(-1,4,N,4).sum((1,3))) for i in range(0,N,687)]); del l
    C=S8-old; P=torch.sigmoid(C+np.log(5/N)); P.fill_diagonal_(0); a,b=torch.where(P>.5); wt=P[a,b]; res.setdefault('stored',[]).append(((old[a,b]*wt).sum()/wt.sum()).item()); del old,C,P
    def mt(A,t): Q=bal(A*t); E=torch.stack([Q[4*i:4*(i+1)].clamp(max=12).exp().view(4,N,4).sum((0,2)) for i in range(N)]); return ((torch.log(.36+.04*E[a,b])*wt).sum()/wt.sum()).item()
    lk=lambda nm:(lambda z:T(z[0])@T(z[1]).T+T(z[2])[:,None]+T(z[3]))(lin(MO[nm],full[s],250,0)); NN=net(s)
    for t in(.35,.5): res.setdefault(('net',t),[]).append(mt(NN,t))
    for nm in MO:
        A=lk(nm)
        for t in(.5,.65,.8): res.setdefault((nm,t),[]).append(mt(A,t))
        if nm in('40','50'):
            for t1,t2 in((.4,.15),(.5,.2),(.4,.3)): res.setdefault((nm+'+net',t1,t2),[]).append(mt(A+NN*t2/t1,t1))
        del A
    print(m,s+1,len(a),f'{time.time()-t0:.0f}s',flush=True)
for k,v in res.items(): print(m,k,'evidence %.3f |'%np.mean(v),np.round(v,3))
