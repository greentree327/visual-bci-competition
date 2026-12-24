"""bl.py with fine windows, shared temporal kernel + unit deviations, per-window principal components, subsampled candidates.
usage: bl2.py MOUSE TEST TRAIN,.. key=val,key=val ..   keys kr km ky (PCs per window; 0 = no dense part) l2M l2D l2S ep"""
import sys; exec(open('/home/user/work/swarm/i/bl.py').read().split("\nif __name__")[0]); NX,NYF=14,12; KEEP=os.environ.get('XF','0')
def fx2(m,s,kind='train'): f=feats(m,s,kind); return np.concatenate([f['xr'],f['xm'].repeat(4,0)],1).reshape(4*N,-1),np.concatenate([f['yr'],f['yraw']],1).reshape(4*N,-1)
class S2(S):
    def __init__(o,m,s,shuf=None):
        o.D=links(m,s); o.O=order(f'ord_{m}_{s}.npz',shuf); o.blk=blocks(o.D,o.O[1],o.O[2]); o.w,e0,e1,o.q=rounds(o.O,o.blk,clk(m,s,CKK)); n,i,j=np.nonzero(o.w>.05); o.wt=o.w[n,i,j]; o.i=4*o.O[1][n]+i; o.j=4*o.O[2][n]+j; o.rr=o.O[0][n]; o.e1=e1; P(m,s,'pairs %.0f, evidence %.0f %.0f'%(o.wt.sum(),e0.sum(),e1.sum())); c=f'/dev/shm/i_f_{m}_{s}.npz'
        if not os.path.exists(c): x,y=fx2(m,s); np.savez(c,x=x.astype(np.float16),y=y.astype(np.float16)); del x,y
        z=np.load(c); o.x,o.y=z['x'].astype(np.float32),z['y'].astype(np.float32)
class B2(torch.nn.Module):
    def __init__(s,U,Px,Py):   # Px list per window (U,k)
        super().__init__(); s.U=U; pa=torch.nn.Parameter; s.Px,s.Py=torch.tensor(Px),torch.tensor(Py); s.M=pa(torch.zeros(Px.shape[1],Py.shape[1])); s.d=pa(torch.zeros(NX,NYF,U)); s.S=pa(torch.zeros(NX,NYF)); s.a=pa(torch.tensor(1.)); s.c=pa(torch.tensor([.5,.5,.5,.5]))
    def uv(s,x,y):
        n,m_=len(x),len(y); X,Y=x.view(n,NX,s.U),y.view(m_,NYF,s.U); D=s.d+s.S[:,:,None]; w=torch.einsum('niu,iju->nju',X,D).flatten(1); t=torch.einsum('mju,iju->miu',Y,D).flatten(1); r=-.5*s.c[0]*(w*w).sum(1); k=-.5*s.c[1]*(t*t).sum(1); L,R=[w],[y]
        if s.M.numel(): px,py=x@s.Px,y@s.Py; u=px@s.M; v=py@s.M.T; L.append(u); R.append(py); r=r-.5*s.c[2]*(u*u).sum(1); k=k-.5*s.c[3]*(v*v).sum(1)
        return torch.cat(L,1),torch.cat(R,1),r,k
    def forward(s,x,y,pr): L,R,r,k=s.uv(x,y); return s.a*pr+L@R.T+r[:,None]+k
DEF=dict(kr=20,km=20,ky=40,l2M=1.,l2D=4.,l2S=.05,ep=10,sub=700,lr=2e-3,lrd=1.5e-3)
def train2(m,TR,TE,**kw):
    c={**DEF,**kw}; U=UN[m]; n=sum(len(s.x) for s,_ in TR); Cx=sum(s.x.T@s.x for s,_ in TR)/n; Cy=sum(s.y.T@s.y for s,_ in TR)/n; h=7*U; kr,km,ky=int(c['kr']),int(c['km']),int(c['ky']); Px=np.zeros((2*h,kr+km),np.float32); Px[:h,:kr]=pcs(Cx[:h,:h],kr); Px[h:,kr:]=pcs(Cx[h:,h:],km); Py=pcs(Cy,ky); torch.manual_seed(0); net=B2(U,Px,Py); out=[]; ep=int(c['ep'])
    o=torch.optim.Adam([{'params':[net.M],'lr':c['lr']},{'params':[net.d,net.S],'lr':c['lrd']},{'params':[net.a,net.c],'lr':1e-2}]); nb=len(TR)*5; sch=torch.optim.lr_scheduler.OneCycleLR(o,[c['lr'],c['lrd'],1e-2],total_steps=ep*nb+1,pct_start=.2); g=np.random.default_rng(0)
    for e in range(ep):
        for t in g.permutation(nb):
            s,R_=TR[t%len(TR)]; I,J,W,pr=R_.p[t//len(TR)]; sb=int(c['sub'])
            if len(I)>sb: a=np.sort(g.choice(len(I),sb,replace=False)); b=np.nonzero(W[a].sum(0).numpy()>.3)[0]; I,J,W,pr=I[a],J[b],W[a][:,b],pr[a][:,b]
            l=-loss(net(s.xt[I],s.yt[J],pr),W)/W.sum()+(c['l2M']*(net.M**2).sum()+c['l2D']*(net.d**2).sum()+c['l2S']*UN[m]*(net.S**2).sum())/2; o.zero_grad(); l.backward(); o.step(); sch.step()
        if e==ep//2 or e==ep-1: out.append([ev(net,*z) for z in TE])
    return net,out
def load2(m,s,shuf=None): q=S2(m,s,shuf); o=R(q); q.xt,q.yt=torch.tensor(q.x),torch.tensor(q.y); q.x=q.xt.numpy(); q.y=q.yt.numpy(); q.D=q.blk=None; return q,o
if __name__=='__main__':
    m,te,tr=sys.argv[1],int(sys.argv[2]),[int(x) for x in sys.argv[3].split(',')]; SS={s:load2(m,s) for s in tr+([te] if te else [])}; base={s:ev(None,*SS[s]) for s in SS}; P('present',{s:round(float(v),3) for s,v in base.items()})
    for c in sys.argv[4:]:
        kw={a:float(b) for a,b in (z.split('=') for z in c.split(',') if z)}; folds=[(tr,te)] if te else [([q for q in tr if q!=s],s) for s in tr]; res=[]
        for a,b in folds: net,o=train2(m,[SS[q] for q in a],[SS[b]],**kw); res.append([float(o[0][0]-base[b]),float(o[1][0]-base[b])])
        P(c,'gain on unseen session, half-way / end:',np.round(res,3).tolist(),'mean %.3f %.3f'%tuple(np.mean(res,0)),'a %.2f c'%net.a.item(),np.round(net.c.tolist(),2))
