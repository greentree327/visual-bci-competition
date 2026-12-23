"""Tail term for Task-3 rows. For every character: G = effect of its clean mean response (other sessions) on the first 40 ms of the NEXT trial, times inverse noise covariance. log LR of 'trial i of character c is followed by trial j' gains G_c.(B_j - p_i) - q_c."""
import numpy as np,torch; from data import *; N=2748; _M={}; T=lambda q:torch.tensor(np.asarray(q,np.float32)); st=lambda z:(z-z.mean(0))/(z.std(0)+.05); sq=lambda c,a,b:np.sqrt(c[...,b]-c[...,a]+.375).astype(np.float32)
def Fe(c,t,e,sg): return np.concatenate([sq(c,min(t+sg*a,t+sg*b),max(t+sg*a,t+sg*b)) for a,b in zip(e[:-1],e[1:])],-1)
def tl3(c,mm,s,TB,held):   # held: use maps that never saw session 4
    z=np.load(f'MA_{mm}.npz'); eh,ey=list(z['eh']),list(z['ey']); tr=(1,2,3) if (held and s==4) else (1,2,3,4); o=torch.load(f"TL_{mm}_{''.join(map(str,tr))}.pt"); oth=[x for x in tr if x!=s]
    for x in oth:
        if (mm,x) not in _M: _M[mm,x]=st(T(Fe(cum(load(mm,x)[0]),250,eh,-1))).view(N,4,-1).mean(1)
    M=sum(_M[mm,x] for x in oth)/len(oth); M=M-M.mean(0); f=M@o['V'][:,:40]; d=TB*(f/f.std(0))@o['Bm']; G=d@o['iR']; return G,.5*(G*d).sum(1),st(T(Fe(c,0,ey,1))),st(T(Fe(c,250,eh,-1)))@o['w']
