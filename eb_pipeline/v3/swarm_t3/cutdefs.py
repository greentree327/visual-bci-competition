"""Held-out Task 2 (session 4 of MOUSE unknown): add 'two images share one sync interval' (cut trials come in pairs) to the order model.
Link types: X = no constraint (this is exactly the old model), W = i,j are halves of one interval, S = control, same as W with the cut data shuffled between trials of a recording."""
import os,sys,resource
os.chdir('/home/user/work/exp_link');sys.path[:0]=['/home/user/work/exp_link','/home/user/work/swarm/d']
s=open('passes.py').read();s=s[:s.index("\nif mode=='proxy':\n    b=None")].replace('torch.set_num_threads(4)','torch.set_num_threads(1)')
s=s.replace('def tailterm(X,B,mm):','def tailterm(X,B,mm,Q):').replace('return g@B.T-(g*(X[:n4_]@o[\'w\'])).sum(1)[:,None]-.5*(g*d).sum(1)[:,None]','h_=(g*(X[:n4_]@o[\'w\'])).sum(1)+.5*(g*d).sum(1)\n    for a_ in range(0,n4_,1024): e_=min(a_+1024,n4_); Q[a_:e_]+=g[a_:e_]@B.T-h_[a_:e_,None]')
assert 'def tailterm(X,B,mm,Q)' in s and 'h_=(g' in s
sys.argv=['passes.py','proxy',sys.argv[1]];exec(s);torch.set_num_threads(1)
import cutlr
def Aof(files,shuf):
    L,f,q_=cutlr.cutlik(files);A=cutlr.parts(L,f)
    if shuf: A=A[np.random.default_rng(len(files[0])+shuf).permutation(len(A))]
    return T(A)
def cum(x): return np.concatenate([np.zeros(x.shape[:2]+(1,),np.uint8),np.cumsum(x,-1,dtype=np.uint8)],-1) if x.sum(-1).max()<256 else 1/0
def loadcum(k,t3=True):
    f=[('train',4*N)]+([('t3',N)] if t3 else []);c=np.zeros((sum(a for _,a in f),UN[k[0]],251),np.uint8);o=0
    for kd,a in f:
        x=load(*k,kd)[0]
        for b_ in range(0,a,2000): assert x[b_:b_+2000].sum(-1).max()<256;np.cumsum(x[b_:b_+2000],-1,dtype=np.uint8,out=c[o+b_:o+min(b_+2000,a),:,1:])
        o+=a;del x
    return c
def late_ip(c,mm,Q,sc):
    U=UN[mm];n=4*N;W=((0,40),(40,110),(180,250),(40,250));E=[]
    for a,z in W:
        x=np.sqrt(c[:n][...,z]-c[:n][...,a]+.375).astype(np.float32).reshape(N,4,U);e=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U));E.append((e-e.mean(0))/e.std(0))
    f=E[3];B=torch.linalg.solve(E[0].T@E[0]+2000*torch.eye(U),E[0].T@f);y=f-E[0]@B;y=y/y.std(0);sh=lambda C:.8*C+.2*torch.diag(torch.diag(C));Cx,Cy=sh(f.T@f/n),sh(y.T@y/n);C=(E[1].T@E[2]+E[2].T@E[1])/2/n;ev,V=torch.linalg.eigh(C);X=RHO*(V*ev.clamp(min=0))@V.T
    H=torch.linalg.solve(Cx,X);p=f@H;R=Cy-X.T@H;iR,iS=torch.linalg.inv(R),torch.linalg.inv(Cy);ld=.5*(torch.logdet(Cy)-torch.logdet(R));pr=p@iR;rr=.5*(pr*p).sum(1);cc=-.5*((y@iR)*y).sum(1)+.5*((y@iS)*y).sum(1)+ld
    for a in range(0,n,1024): z_=min(a+1024,n);Q[a:z_,:n]+=sc*(pr[a:z_]@y.T-rr[a:z_,None]+cc)
def prev_ip(c,mm,Q,sc):
    import fitb;torch.set_num_threads(1);o=torch.load(f"PB_{mm}_{'123' if mm==pm else '1234'}.pt");e0,Y,M=fitb.parts(c);tr=[1,2,3] if mm==pm else [1,2,3,4]
    if CUR is not None:
        for s_ in tr:
            if (mm,s_) not in MEANS: MEANS[mm,s_]=(M if s_==CUR[1] else fitb.parts(loadcum((mm,s_),False))[2])
        M=sum(MEANS[mm,s_] for s_ in tr if s_!=CUR[1])/(len(tr)-1)
    f=M@o['V'];f=(f-f.mean(0))/f.std(0)
    for (B0,L,Bh),y in zip(o['win'],Y):
        w=torch.linalg.solve_triangular(L,(y-e0@B0).T,upper=False).T;p=PV*(f@Bh);h=.5*(p*p).sum(1)
        for a in range(0,N,256): Q[4*a:min(4*a+1024,4*N),:4*N]+=sc*(p[a:a+256]@w.T-h[a:a+256,None]).repeat_interleave(4,0)
def links(c,mm,NET):
    z=np.load(f'MA_{mm}.npz');w,iR,iS=z['w'],z['iR'],z['iS'];X,B=F(c,250,list(z['eh']),-1),F(c,0,list(z['ey']),1);X=(X-X.mean(0))/(X.std(0)+.05);B=(B-B.mean(0))/(B.std(0)+.05);n=len(X);Un=UN[mm];X,B,iR,iS=T(X),T(B),T(iR),T(iS);nh,ny=X.shape[1]//Un,B.shape[1]//Un
    ln=torch.nn.functional.linear;ge=torch.nn.functional.gelu;d=torch.load(f'{NET}_{mm}.pt');mlp=lambda p,x:ln(ge(ln(ge(ln(x,d[p+'.0.weight'],d[p+'.0.bias'])),d[p+'.3.weight'],d[p+'.3.bias'])),d[p+'.6.weight'],d[p+'.6.bias']);rt=lambda x,k:x.view(len(x),k,Un).mean(2)*3
    p=X@d['w'];u=mlp('f',torch.cat([X,rt(X,nh),p],1));v=mlp('g',torch.cat([B,rt(B,ny)],1));q=.5*(((B@iS)*B).sum(1)-((B@iR)*B).sum(1));pr=p@iR;h=.5*(pr*p).sum(1);Q=torch.empty(n,n)
    for a in range(0,n,1024): s_=slice(a,a+1024);Q[s_]=(d['a']*(pr[s_]@B.T-h[s_,None]+q)+u[s_,:-1]@v[:,:-1].T/4+v[:,-1])*TS[mm]
    if TB>0:   # tail term, blockwise
        tailterm(X,B,mm,Q)
    late_ip(c,mm,Q,TS[mm]);prev_ip(c,mm,Q,TS[mm]/.8)
    i_=torch.arange(n);Q[i_,i_]=-40.;o_=torch.arange(4);b_=torch.arange(N);Q[(4*b_[:,None,None]+o_[None,:,None]),(4*b_[:,None,None]+o_[None,None,:])]=-40.
    r=torch.zeros(n)
    for _ in range(4):
        m_=torch.stack([(Q[a:a+1024]+r[a:a+1024,None]).logsumexp(0) for a in range(0,n,1024)]);k=m_.logsumexp(0);r=-torch.cat([(Q[a:a+1024]-k).logsumexp(1) for a in range(0,n,1024)])
    for a in range(0,n,1024): Q[a:a+1024]=(Q[a:a+1024]+r[a:a+1024,None]-k+np.log(n)).clamp(max=12).exp()
    return Q   # likelihood RATIO, float32
def mul_ip(l,A,div=False):
    for a in range(0,len(l),1024): x=A[a:a+1024]@A.T; l[a:a+1024]=l[a:a+1024]/x if div else l[a:a+1024]*x
def mv(l,y): return torch.cat([l[a:min(a+1024,n4),:n4]@y for a in range(0,n4,1024)])
def mtv(l,y): return sum(l[a:min(a+1024,n4),:n4].T@y[a:a+1024] for a in range(0,n4,1024))
def balc(l,w,fwd=True):
    v=torch.ones(n4);W=w.sum();f,g=(mv,mtv) if fwd else (mtv,mv)
    for _ in range(4): u=W/f(l,w*v).clamp(min=1e-3);v=W/g(l,w*u).clamp(min=1e-3)
    return u,v
def rss(t):
    x={a.split(':')[0]:int(a.split()[1])/1e6 for a in open('/proc/self/status') if a.startswith(('VmRSS','VmHWM'))};print('      mem',t,x,flush=True)
def gsw(l,a_,b_): return torch.cat([((l[4*a:min(4*a+1024,n4),:n4]*a_[4*a:4*a+1024,None])*b_).view(-1,4,N,4).sum((1,3)) for a in range(0,N,256)])
def prep3(k):
    global CUR;CUR=k;c=loadcum(k);trim(0);rss('cum');l=links(c,k[0],NT);CUR=None;del c;trim(0);q=PT[k].float();Q=ckq(k);m=Q.view(N,4,5).sum(1).clamp(max=1)
    rss('links');uv=[balc(l,Q[:,r]) for r in range(5)];rss('bal');fs=[f'train/{k[0]}/session{k[1]}',f'test/task3/{k[0]}/session{k[1]}'];out={}
    for t in 'XWS':
        if t!='X': A=Aof(fs,0 if t=='W' else 7);mul_ip(l,A)
        h=l[n4:,n4:].clone();h[I_,I_]=0;T3=.04*(l[:n4,n4:].reshape(N,4,N).sum(1)@q+(l[n4:,:n4].reshape(N,N,4).sum(2).T@q).T+q.T@h@q);del h;e=[]
        for r in range(5): w=Q[:,r];u,v=uv[r];ms=(1-m[:,r][:,None]*m[:,r]).clamp(min=0);e.append(ms*T3/.36+gsw(l,w*u,w*v))
        out[t]=torch.log(torch.stack(e)+1e-3)
        if t!='X': mul_ip(l,A,True)
    return out
def readout3(l,Q,q,Rs):
    o=[]
    for fwd in(1,0):
        X=[torch.zeros(N,N) for _ in range(4)];uv=[]
        for r in range(5):
            u,v=balc(l,Q[:,r],bool(fwd))
            uv.append((u,v))
        for t,R in Rs.items():
            if t!='X': mul_ip(l,AA[t])
            for r in range(5):
                w=Q[:,r];u,v=uv[r];Rr=R[r] if fwd else R[r].T;wu=w*u
                if fwd: Z=torch.cat([(l[4*a:4*a+1024]*wu[4*a:4*a+1024,None]).view(-1,4,n4).sum(1) for a in range(0,N,256)])
                else: Z=torch.cat([(l[a:min(a+1024,n4),:n4]*wu).view(-1,N,4).sum(2) for a in range(0,n4,1024)]).T.contiguous()
                Z=(Z*v).view(N,N,4);Z[I_,I_]=0;QR=q@Rr
                for j in range(4): X[j]+=w[j::4][:,None]*(.2/len(Rs)+Z[:,:,j].T.contiguous()@QR)
            if t!='X': mul_ip(l,AA[t],True)
        o.append(sum(torch.log(x+1e-3) for x in X))
    return o
b=None;k2=(m,4)
def rep(lab,ms,base=None):
    C,w=cf(ms);a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign'];o=U[a,I];b_=o if base is None else base
    print(m,f'{lab:28s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b_).mean():+.2f} +- {(o-b_).std()/2748**.5:.2f})',f'{time.time()-t0:.0f}s',flush=True);return C,o
for n_ in [n_ for n_,v in list(globals().items()) if n_ in('P','B','F6','N1','D','A','R','H','z','g','L','LL')]: del globals()[n_]
import gc;gc.collect()
C0,_=rep('v9 blend',V2[k2]);J={t:0. for t in 'XWS'}
import ctypes,gc,fitb;torch.set_num_threads(1);trim=ctypes.CDLL('libc.so.6').malloc_trim;JP='/dev/shm/d_J_%s.npz'%m
if os.path.exists(JP): z_=np.load(JP);J={t:torch.tensor(z_[t]) for t in 'XWS'};del z_
else:
    import ctypes,fitb;trim=ctypes.CDLL('libc.so.6').malloc_trim
    for mm in('mice1','mice2'):
        eh=list(np.load(f'MA_{mm}.npz')['eh'])
        for s_ in((1,2,3) if mm==pm else(1,2,3,4)):
            c=loadcum((mm,s_),False);trim(0);MEANS[mm,s_]=fitb.parts(c)[2];a_=F(c,250,eh,-1);MT[mm,s_]=T((a_-a_.mean(0))/(a_.std(0)+.05)).view(N,4,-1).mean(1);del c,a_;trim(0)
    big=sorted(((v.nbytes if hasattr(v,'nbytes') else 0)/1e6,n_) for n_,v in list(globals().items()) if hasattr(v,'nbytes'));print(big[-14:])
    rss('base');PT={k_:v_.half() for k_,v_ in PT.items()};gc.collect();trim(0)
    print('means ready peak %.1f GB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True)
    for k in K:
        e=prep3(k);trim(0)
        for t in list(e): J[t]=(J[t]+e.pop(t)).half()
        # evidence of this recording alone is not meaningful here; only log progress
        print('  ',k,f'{time.time()-t0:.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB',flush=True)
    for t in J: J[t][:,I_,I_]=-9
    np.savez(JP,**{t:J[t].numpy() for t in J})
fs=[f'train/{m}/session4'];AA={'W':Aof(fs,0),'S':Aof(fs,7)};Q=ckq(k2);lk=links(loadcum(k2,False),m,NT)
base={}
for nm,ts in(('old model','X'),('+ cut pairs','XW'),('+ shuffled cuts','XS')):
    JJ=torch.cat([J[t].float() for t in ts]);S=torch.logsumexp(JJ,0)-np.log(len(JJ));p=norm(torch.sigmoid(S+pri)).clamp(max=1);print(nm,'links >.5 %d >.9 %d >.99 %d'%tuple((p>x).sum().item() for x in(.5,.9,.99)),'sum p2 %.0f'%(p*p).sum(),flush=True)
    sm=torch.softmax(JJ,0);R={t:p*sm[5*i:5*i+5] for i,t in enumerate(ts)};del JJ,sm;C=C0
    for it in(1,2,3): q=sink(C);x,y=readout3(lk,Q,q,R);C,o=rep(f'{nm} pass {it}',V2[k2]+[c0(x),c0(y)],base.get(it));base.setdefault(it,o)
