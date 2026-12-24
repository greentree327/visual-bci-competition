"""Does the noise covariance of a single-trial decoder (Task-3 proxy: repeat 4 of session 4 unknown) improve when the residuals of the Task-1 groups (20 repeats each, labels not needed) are added?"""
import numpy as np,torch,time; from data import *; torch.set_num_threads(4); N=2748; t0=time.time(); T=lambda q:torch.tensor(np.asarray(q,np.float32)); ED=(30,45,60,75,90,110,130,160,200,250)
fe=lambda c:np.concatenate([np.sqrt(c[...,b]-c[...,a]+.375) for a,b in zip(ED[:-1],ED[1:])],-1).astype(np.float32)
for m in('mice1','mice2'):
  for s in(4,1):
    Tm=0; R=[];R1=[]
    for q in(1,2,3,4):
        x=fe(cum(load(m,q)[0])).reshape(N,4,-1); y=fe(cum(load(m,q,'t1')[0])).reshape(340,20,-1)
        if q==s: te=x[:,3]; kn=x[:,:3]; mu=kn.mean((0,1)); r=(kn-kn.mean(1,keepdims=True))*(3/2)**.5; tm=kn.mean(1)-mu
        else: r=(x-x.mean(1,keepdims=True))*(4/3)**.5; Tm=Tm+(x.mean(1)-x.mean((0,1)))/3
        r1=(y-y.mean(1,keepdims=True))*(20/19)**.5; R.append((q,r.reshape(-1,x.shape[-1]),2/3 if q==s else 3/4)); R1.append((q,r1.reshape(-1,x.shape[-1]),19/20))
    def cv(L): S=0;d=0; 
    # weighted covariance: each residual set counts by its degrees of freedom
    def cov(L):
        S=0;d=0
        for _,r,f in L: r=T(r); S=S+(r.T@r)*f; d+=len(r)*f
        return S/d,d
    own=[a for a in R if a[0]==s]; own1=[a for a in R1 if a[0]==s]
    sets={'this session, train only':own,'this session, + Task 1':own+own1,'all sessions, train only':R,'all sessions, + Task 1':R+R1,'Task 1 only, all sessions':R1}
    for lab,L in sets.items():
        S,d=cov(L); best=None; S=S.double()
        for wo in(.6,.75):
            M=(T(wo*Tm+(1-wo)*tm)).double(); M=M-M.mean(0); X=T(te-mu).double(); ne=1/(wo**2/12+(1-wo)**2/3)
            for sh in(.02,.05,.1,.2):
                Sn=(1-sh)*S+sh*torch.diag(torch.diag(S)); e,V=torch.linalg.eigh(Sn); Wh=V/e.sqrt()          # noise white
                Mw,Xw=M@Wh,X@Wh; b,U_=torch.linalg.eigh(Mw.T@Mw/N); b=(b-1/ne).clamp(min=0)                  # signal variance per direction
                g=b/(b+1/ne); P=(Mw@U_)*g; v=1+b/(1+b*ne); Y=Xw@U_; A=(Y/v)@P.T-.5*((P/v)*P).sum(1)
                for te_ in(.5,.7,.85,1.): nl=-torch.log_softmax(te_*A,1).diagonal().mean().item(); best=min(best or (9e9,),(nl,sh,wo,te_,(A.argmax(1)==torch.arange(N)).double().mean().item(),(A>=A.diagonal()[:,None]).double().sum(1).median().item()))
        print(m,f's{s}',f'{lab:28s} df {d:6.0f} nll {best[0]:.4f} top1 {best[4]:.4f} median rank {best[5]:.0f} (shrink {best[1]}, other sessions {best[2]}, temp {best[3]}) {time.time()-t0:.0f}s',flush=True)
