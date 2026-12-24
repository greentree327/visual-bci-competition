"""Link matrices from low-rank factors in row blocks (same numbers as full3/real10 links(), <1 GB). usage: lean.py TAG PM('' or mouse whose session 4 is unseen) rec,rec,...   TAG base|full ; output /dev/shm/b_{TAG}{PM}_{mouse}_{s}.npy (int8 x10, 5N x 5N, last N rows/cols = Task-3 repeat through its posterior)"""
import sys,os,time; tag,PMX,recs=sys.argv[1:4]; os.environ.update(TB='0',PV='.1' if tag=='full' else '0',RHO='.6' if tag=='full' else '0',CK='single',NET='l3s1',TS='.8,.9'); sys.argv=['x','real']; HERE=os.getcwd()
os.chdir('/home/user/work/exp_link'); sys.path.insert(0,'.'); s=open('real10.py').read(); s=s[:s.index('def G4(l)')].replace('torch.set_num_threads(4)','torch.set_num_threads(1)')
a=s.index("    Z=(p@iR)@y.T-.5"); b=s.index("; print('    late term'"); s=s[:a]+"    return (p@iR,y,-.5*((p@iR)*p).sum(1),-.5*((y@iR)*y).sum(1)+.5*((y@iS)*y).sum(1)+ld)"+s[s.index("\n",b):]
s=s.replace("Z=Z+p@w.T-.5*(p*p).sum(1)[:,None]","Z=Z+[(p,w,-.5*(p*p).sum(1))]").replace("f=(f-f.mean(0))/f.std(0); Z=0","f=(f-f.mean(0))/f.std(0); Z=[]").replace("return Z.repeat_interleave(4,0)","return Z")
exec(s); torch.set_num_threads(1); torch.set_grad_enabled(False); NT='l3s1'; n4=4*N; I_=torch.arange(N)
if PMX: _mode='proxy'; pm=PMX
def factors(c,mm):
    z=np.load(f'MA_{mm}.npz'); w,iR,iS=T(z['w']),T(z['iR']),T(z['iS']); X,B=F(c,250,list(z['eh']),-1),F(c,0,list(z['ey']),1); X=T((X-X.mean(0))/(X.std(0)+.05)); B=T((B-B.mean(0))/(B.std(0)+.05)); Un=UN[mm]; nh,ny=X.shape[1]//Un,B.shape[1]//Un; ln=torch.nn.functional.linear; ge=torch.nn.functional.gelu; rt=lambda x,k:x.view(len(x),k,Un).mean(2)*3
    d=torch.load(f'{NT}_{mm}.pt'); mlp=lambda p,x:ln(ge(ln(ge(ln(x,d[p+'.0.weight'],d[p+'.0.bias'])),d[p+'.3.weight'],d[p+'.3.bias'])),d[p+'.6.weight'],d[p+'.6.bias']); p=X@d['w']; u=mlp('f',torch.cat([X,rt(X,nh),p],1)); v=mlp('g',torch.cat([B,rt(B,ny)],1)); q=.5*(((B@iS)*B).sum(1)-((B@iR)*B).sum(1)); t=TS[mm]; a=d['a']; n=len(X)
    L=[torch.cat([a*t*(p@iR),u[:,:-1]*t/4],1)]; Rr=[torch.cat([B,v[:,:-1]],1)]; r=-.5*a*t*((p@iR)*p).sum(1); k=t*(a*q+v[:,-1]); lo=[]
    if RHO>0: lo.append([x*t if i!=1 else x for i,x in enumerate(late(c,mm))])
    if PV>0:
        for P_,W_,rr in prevterm(c,mm): e=t/.8; lo.append([(P_*e).repeat_interleave(4,0),W_,(rr*e).repeat_interleave(4,0),0])
    if lo:
        z4=torch.zeros(n-n4,sum(x[0].shape[1] for x in lo)); L.append(torch.cat([torch.cat([x[0] for x in lo],1),z4])); Rr.append(torch.cat([torch.cat([x[1] for x in lo],1),z4]))
    r4=sum(x[2] for x in lo) if lo else 0; k4=sum(x[3] for x in lo) if lo else 0
    return torch.cat(L,1),torch.cat(Rr,1).T,r,k,r4,k4
def mat(c,mm):
    A,Bt,r,k,r4,k4=factors(c,mm); n=len(A); Q=torch.empty(n,n,dtype=torch.float16)
    for i in range(0,n,687):
        e=min(i+687,n); q=A[i:e]@Bt+r[i:e,None]+k; t=min(e,n4)
        if i<n4 and not isinstance(r4,int): q[:t-i,:n4]+=r4[i:t,None]+k4
        ii=torch.arange(i,e); q[ii-i,ii]=-40.
        if i<n4: jj=torch.arange(i,t); 
        if i<n4:
            for o in range(4): q[jj-i,jj//4*4+o]=-40.
        Q[i:e]=q
    rr=torch.zeros(n)
    for _ in range(4):
        mx=torch.full((n,),-1e9); m2=[]
        kk=None
        for i in range(0,n,687): x=torch.logsumexp(Q[i:i+687].float()+rr[i:i+687,None],0); kk=x if kk is None else torch.logaddexp(kk,x)
        rr=torch.cat([-torch.logsumexp(Q[i:i+687].float()-kk,1) for i in range(0,n,687)])
    return Q,rr,-kk+np.log(n)
if __name__=='__main__':
    for R_ in recs.split(','):
        k=(R_[:5],int(R_[5:])); t1=time.time(); CUR=k; x_=np.concatenate([load(*k)[0],load(*k,'t3')[0]])
        if k==('mice2',4) and os.environ.get('Z56','1')=='1': x_[:,56]=x_[np.random.default_rng(0).permutation(len(x_)),56]   # unit 56 only marks a block in time: used by the clock, not by the links
        c=cum(x_); del x_; Q,rr,kk=mat(c,k[0]); del c; q=PT[k]; O=np.lib.format.open_memmap(f'/dev/shm/i_{tag}{PMX}_{k[0]}_{k[1]}.npy','w+',np.int8,(5*N,5*N)); I=lambda x:(x*10).round().clamp(-127,127).to(torch.int8).numpy()
        g=lambda i,j,x,y:(Q[i:j,x:y].float()+rr[i:j,None]+kk[x:y]).clamp(max=12); acc=torch.zeros(N,n4)
        for i in range(0,n4,916): O[i:i+916,:n4]=I(g(i,i+916,0,n4)); O[i:i+916,n4:]=I(torch.log(g(i,i+916,n4,5*N).exp()@q+1e-3))
        tt=torch.zeros(N,N)
        for i in range(n4,5*N,687): acc+=q[i-n4:i-n4+687].T@g(i,i+687,0,n4).exp(); x=g(i,i+687,n4,5*N).exp(); j=torch.arange(len(x)); x[j,j+i-n4]=0; tt+=q[i-n4:i-n4+687].T@x
        O[n4:,:n4]=I(torch.log(acc+1e-3)); O[n4:,n4:]=I(torch.log(tt@q+1e-3)); O.flush(); print(k,PMX,f'{time.time()-t1:.0f}s',flush=True); del Q,O,acc,tt
