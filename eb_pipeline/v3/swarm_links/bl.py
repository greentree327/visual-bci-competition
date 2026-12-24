"""Structured bilinear link term learned on certain real pairs, on top of the present score, same-round negatives.
z = a*present + x' (Px M Py' + same-unit part) y - c1/2|x'M|^2 - c2/2|My|^2.   usage: bl.py MOUSE TEST TRAIN,.. CFG CFG .. (CFG kx_r,kx_m,ky,l2M,l2D,epochs) ; TEST=0: cross-validation inside TRAIN"""
import sys; exec(open('/home/user/work/swarm/i/gr.py').read().split("\nif __name__")[0])
NXr,NXm,NY=4,3,6
def pcs(C,k): e,V=np.linalg.eigh(C); return (V[:,::-1][:,:k]/np.sqrt(e[::-1][:k])).astype(np.float32)
class BL(torch.nn.Module):
    def __init__(s,U,Px,Py,d=1):
        super().__init__(); s.U=U; pa=torch.nn.Parameter; s.Px,s.Py=torch.tensor(Px),torch.tensor(Py); s.M=pa(torch.zeros(Px.shape[1],Py.shape[1])); s.d=pa(torch.zeros(NXr+NXm,NY,U)); s.a=pa(torch.tensor(1.)); s.c=pa(torch.tensor([.5,.5])); s.ud=d
    def uv(s,x,y):   # low-rank factors of the added score: L (n,k) R (m,k), row and column offsets
        px,py=x@s.Px,y@s.Py; u=px@s.M; v=py@s.M.T; L,R=[u],[py]
        if s.ud: X=x.view(len(x),-1,s.U); w=torch.einsum('niu,iju->nju',X,s.d).flatten(1); L.append(w); R.append(y)
        return torch.cat(L,1),torch.cat(R,1),-.5*s.c[0]*(u*u).sum(1),-.5*s.c[1]*(v*v).sum(1)
    def forward(s,x,y,pr): L,R,r,k=s.uv(x,y); return s.a*pr+L@R.T+r[:,None]+k
def ev(net,s,o):
    with torch.no_grad(): return np.mean([lossn(net(s.xt[I],s.yt[J],pr) if net else pr,W).item() for I,J,W,pr in o.p])
def train(m,TR,TE,cfg,verbose=True):
    kr,km,ky,l2M,l2D,ep=cfg; U=UN[m]; n=sum(len(s.x) for s,_ in TR); Cx=sum(s.x.T@s.x for s,_ in TR)/n; Cy=sum(s.y.T@s.y for s,_ in TR)/n; q=NXr*U; kr,km,ky=int(kr),int(km),int(ky); Px=np.zeros((7*U,kr+km),np.float32); Px[:q,:kr]=pcs(Cx[:q,:q],kr); Px[q:,kr:]=pcs(Cx[q:,q:],km); Py=pcs(Cy,ky); torch.manual_seed(0); net=BL(U,Px,Py,l2D<900); nw=sum(s.wt.sum() for s,_ in TR); out=[]
    o=torch.optim.Adam([{'params':[net.M],'lr':4e-3},{'params':[net.d],'lr':1.5e-3},{'params':[net.a,net.c],'lr':1e-2}]); nb=len(TR)*5; sch=torch.optim.lr_scheduler.OneCycleLR(o,[4e-3,1.5e-3,1e-2],total_steps=int(ep)*nb+1,pct_start=.2); g=np.random.default_rng(0)
    for e in range(int(ep)):
        for t in g.permutation(nb):
            s,R_=TR[t%len(TR)]; I,J,W,pr=R_.p[t//len(TR)]; l=-loss(net(s.xt[I],s.yt[J],pr),W)/W.sum()+(l2M*(net.M**2).sum()+l2D*(net.d**2).sum())/2; o.zero_grad(); l.backward(); o.step(); sch.step()
        if e==int(ep)//2 or e==int(ep)-1: out.append([ev(net,*z) for z in TE])
    return net,out
def load_s(m,s,shuf=None): q=S(m,s,shuf); o=R(q); q.xt,q.yt=torch.tensor(q.x),torch.tensor(q.y); q.D=q.blk=None; return q,o
if __name__=='__main__':
    m,te,tr=sys.argv[1],int(sys.argv[2]),[int(x) for x in sys.argv[3].split(',')]; SS={s:load_s(m,s) for s in tr+([te] if te else [])}; base={s:ev(None,*SS[s]) for s in SS}; P('present',{s:round(v,3) for s,v in base.items()})
    for c in sys.argv[4:]:
        cfg=[float(x) for x in c.split(',')]; folds=[(tr,te)] if te else [([q for q in tr if q!=s],s) for s in tr]; res=[]
        for a,b in folds: net,o=train(m,[SS[q] for q in a],[SS[b]],cfg); res.append([o[0][0]-base[b],o[1][0]-base[b]])
        P(c,'gain on unseen session, half-way / end:',np.round(res,3).tolist(),'mean %.3f %.3f'%tuple(np.mean(res,0)),'a %.2f c %.2f %.2f'%(net.a.item(),*net.c.tolist()))
