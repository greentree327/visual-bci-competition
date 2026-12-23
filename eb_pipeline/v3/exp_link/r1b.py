# real boundaries: char x char link evidence per recording. usage: r1.py MOUSE
import sys,numpy as np,torch,time; from data import *; import data as D_
D_.PRE[:]=[0,2,5,10,20,40,80,130,190]; D_.POST[:]=[0,2,5,10,20,40]; m=sys.argv[1]; torch.set_num_threads(2); T=lambda q:torch.tensor(np.asarray(q,np.float32)); ck=torch.load(f'l2_{m}.pt',weights_only=False); w=ck['net']
def tower(p,x): return torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(x,w[p+'.1.weight'],w[p+'.1.bias'])),w[p+'.4.weight'],w[p+'.4.bias'])
def emb(a,b): 
    p,q=a@w['PW'],b@w['PL']; u,v=tower('f',a),tower('g',b); return torch.cat([p,u[:,:-1]/8],1),torch.cat([q,v[:,:-1]],1),-.5*(p**2).sum(1),-.5*((b@ck['K0'])*b).sum(1)+v[:,-1]
def cal(U,V,c,d):  # temperature on held-out surrogate pairs
    S=U@V.T+c[:,None]+d; best=None
    for t in(.1,.15,.2,.25,.3,.4,.5,.7,1.):
        v=(np.log(len(S))-torch.nn.functional.cross_entropy(S.T*t,torch.arange(len(S)))).item(); best=max(best or (-9,0),(v,t))
    return best
for s in(1,2,3,4):
    x,y=load(m,s); c=cum(x); te=np.isin(y,np.unique(y)[ck['ch']]) if False else np.isin(np.repeat(np.arange(2748),4),ck['ch']); a,b=(pre(c[te],210)-ck['M1'][s])/ck['S1'][s],(post(c[te],210)-ck['M2'][s])/ck['S2'][s]; mi,t=cal(*emb(T(a),T(b)))
    a,b=pre(c,250),post(c,0); a,b=(a-a.mean(0))/ck['S1'][s],(b-b.mean(0))/ck['S2'][s]; U,V,cc,dd=emb(T(a),T(b)); n=len(U); r=torch.zeros(n);k=torch.zeros(n); CH=1832
    f=lambda i:(U[i:i+CH]@V.T+cc[i:i+CH,None]+dd)*t
    for it in range(4):   # Sinkhorn-like balancing
        k=torch.full((n,),-1e9)
        for i in range(0,n,CH): q=f(i)+r[i:i+CH,None]; k=torch.logaddexp(k,torch.logsumexp(q,0))
        rr=[torch.logsumexp(f(i)-k,1) for i in range(0,n,CH)]; r=-torch.cat(rr)
    E=torch.zeros(2748,2748); mx=[]; LR=np.empty((n,n),np.float16)
    for i in range(0,n,CH): q0=f(i)+r[i:i+CH,None]-k; LR[i:i+CH]=(q0+np.log(n)).numpy(); q=q0.exp(); mx.append(q.max(1)[0]); E[i//4:(i+CH)//4]=q.view(-1,4,2748,4).sum((1,3))
    np.save(f'LR_{m}_{s}.npy',LR); np.save(f'E_{m}_{s}.npy',E.numpy()); print(m,s,'surrogate MI after temperature %.2f nats (T %.2f)'%(mi,t),'| real boundary: mean max link prob %.4f, 99.9%% %.3f, expected same-char %.3f'%(torch.cat(mx).mean(),torch.cat(mx).quantile(.999),E.diag().mean()),flush=True)
