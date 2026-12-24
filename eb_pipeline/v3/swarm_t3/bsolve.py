"""agent b's Task-3 read-out (t3bp.py solve()), same formulas, on the pieces of prepreal.py"""
import numpy as np,torch,sys; sys.path.append('/home/user/work/swarm/b'); from idread import marg; N=2748; T=lambda q:torch.tensor(np.asarray(q,np.float32))
def bsolve(DD,J):
    R0=DD['R']; n=R0*N; ch=torch.arange(n)//R0; clk=np.concatenate([np.log(DD['clk'].numpy().reshape(N,R0,5)+1e-3),np.zeros((N,5-R0,5),np.float32)],1); Rm=lambda r:(lambda x:x.fill_diagonal_(0))(J[r].float().exp()); M1=np.zeros((N,5,5)); M2=np.zeros((N,5,5)); Lk=DD['Lk']
    for it in range(3):
        a=marg(M1+M2,clk); Qp=a*np.exp(-M2); Qs=a*np.exp(-M1); Qp/=Qp.sum(1,keepdims=True); Qs/=Qs.sum(1,keepdims=True)
        if it==2: break
        N1=np.zeros_like(M1);N2=np.zeros_like(M2)
        for r in range(5):
            R=Rm(r); qp,qs=T(Qp[:,:,r]),T(Qs[:,:,r]); w1,w2=qp[:,:R0].reshape(-1),qs[:,:R0].reshape(-1); mp,ms=qp[:,R0:].sum(1),qs[:,R0:].sum(1); z1=torch.zeros(n);z2=torch.zeros(n)
            for i in range(0,N,256):
                q=slice(R0*i,R0*(i+256)); X=Lk[q].float()
                z1+=((X*w1[q][:,None]).view(-1,R0,n).sum(1)+mp[i:i+256,None]).mul_(R[i:i+256][:,ch]).sum(0); z2[q]=(((X*w2).view(len(X),N,R0).sum(2)+ms)*R[ch[q]]).sum(1)
            N1[:,:R0,r]=torch.log(z1+(1-R.sum(0)).clamp(min=0)[ch]+1e-3).view(N,R0); N2[:,:R0,r]=torch.log(z2+(1-R.sum(1)).clamp(min=0)[ch]+1e-3).view(N,R0)
        M1,M2=N1,N2
    mc=T(a[:,R0:].sum(1)/(5-R0)); tot=0.; x1=1/DD['E1'].float().mean(0); x2=1/DD['E2'].float().mean(0); e=lambda k,t:DD[k][t::R0].float().exp_()
    for r in range(5):
        R=Rm(r); w1,w2=T(Qp[:,:R0,r]).reshape(-1),T(Qs[:,:R0,r]).reshape(-1); mp,ms=T(Qp[:,R0:,r]).sum(1),T(Qs[:,R0:,r]).sum(1); A=sum((e('F1',t)*w1[t::R0,None]*x1).T@(R*e('g1',t)) for t in range(R0)); B=sum((e('F2',t)*w2[t::R0,None]*x2).T@(R.T*e('g2',t)) for t in range(R0))
        tot=tot+mc[:,r]*((R.T@mp)+(1-R.sum(0)).clamp(min=0)+1e-3+DD['h1']*A)*((R@ms)+(1-R.sum(1)).clamp(min=0)+1e-3+DD['h2']*B)
    print('   b read-out: known round certainty %.2f, hidden %.2f'%(a[:,:R0].max(2).mean(),(mc/mc.sum(1,keepdim=True)).max(1)[0].mean()),flush=True); return torch.log(tot+1e-9)
