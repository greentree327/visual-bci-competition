import os,sys,numpy as np; sys.dont_write_bytecode=True; sys.path[:0]=['/home/user/work/exp_link','/home/user/work/swarm/b']; from data import load,cum,UN; import itertools
H='/home/user/work/swarm/i/'; N=2748; LT=np.exp(np.arange(-128,128)/10.).astype(np.float32); PM=np.array(list(itertools.permutations(range(5))))
def marg(X):
    s=sum(X[:,PM[:,r],r] for r in range(5)); s-=s.max(1,keepdims=True); w=np.exp(s); w/=w.sum(1,keepdims=True); Q=np.zeros_like(X)
    for r in range(5):
        for j in range(5): Q[:,j,r]=w[:,PM[:,r]==j].sum(1)
    return Q
def order(f,shuf=None,cap=.98):
    if f.startswith('ord'): z=np.load(H+f); r,a,b=np.unravel_index(z['i'],(5,N,N)); p=z['v'].astype(np.float32)
    else: z=np.load(f); r,a,b=z['r'].astype(int),z['a'].astype(int),z['b'].astype(int); p=z['p'].astype(np.float32); k=p>.005; r,a,b,p=r[k],a[k],b[k],p[k]
    k=a!=b; r,a,b,p=r[k],a[k],b[k],np.minimum(p[k],cap)
    if shuf is not None: q=np.random.default_rng(shuf).permutation(N); a,b=q[a],q[b]
    return r,a,b,p
def rounds(O,blk,ck,it=4):
    """BP of trial rounds given the order. blk = LR [pairs,4,4]. returns pair weights w[n,i,j], evidence with clock-only rounds, with refined rounds"""
    r,a,b,p=O; M1=np.zeros((N,5,5)); M2=np.zeros((N,5,5)); oa=np.zeros((N,5)); ob=np.zeros((N,5)); np.add.at(oa,(a,r),p); np.add.at(ob,(b,r),p); fa=np.maximum(1,oa); fb=np.maximum(1,ob); ev=[]
    for t in range(it+1):
        q=marg(M1+M2+ck); Qs=q*np.exp(-M2); Qp=q*np.exp(-M1); Qs/=Qs.sum(1,keepdims=True); Qp/=Qp.sum(1,keepdims=True)   # M1 from predecessor, M2 from successor
        qa,qb=Qs[a,:,r],Qp[b,:,r]; core=blk*qa[:,:4,None]*qb[:,None,:4]; S=core.sum((1,2))+1-(1-qa[:,4])*(1-qb[:,4]); ev.append(np.log1p(p*(S-1)))
        if t==it: break
        X=np.einsum('ni,nij->nj',qa[:,:4],blk)+qa[:,4:]; Y=np.einsum('nj,nij->ni',qb[:,:4],blk)+qb[:,4:]
        n1=np.zeros((N,4,5)); n2=np.zeros((N,4,5)); 
        for j in range(4): np.add.at(n1[:,j],(b,r),p/fb[b,r]*X[:,j]); np.add.at(n2[:,j],(a,r),p/fa[a,r]*Y[:,j])
        M1[:,:4]=np.log(n1+np.maximum(1-ob,0)[:,None]+1e-3); M2[:,:4]=np.log(n2+np.maximum(1-oa,0)[:,None]+1e-3)
    post=p*S/(1-p+p*S); w=core*(post/S)[:,None,None]; global W0; W0=p[:,None,None]*qa[:,:4,None]*qb[:,None,:4]; return w,ev[0],ev[-1],q
def blocks(D,a,b):
    o=np.arange(4); return LT[np.asarray(D[(4*a[:,None]+o)[:,:,None],(4*b[:,None]+o)[:,None,:]]).astype(np.int16)+128]
def clk(m,s,kind='old'):
    if kind=='none': return np.zeros((N,5,5))
    from real import clock; from cal import ck; return ck(f'{m}_{s}','',kind).astype(np.float64)
