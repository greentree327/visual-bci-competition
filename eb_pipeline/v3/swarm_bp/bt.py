"""Block test (non-circular truth): unit 56 of mice2 s4 is silent in one block = last ~74% of round 5. The order is shared, so in ANY other recording a character with an off trial sits in the late part of round 5.
gain = mean log p(x|label)/p(x) in nats per character, label = character has an off trial (1623) or not (1125); claimed = what the clock itself expects if its posteriors are right."""
import numpy as np; from xr import KS,SG; N=2748
v=np.load('/dev/shm/g_u56.npy').sum(1).reshape(N,4); OFF=v<3; A=OFF.any(1); pA=A.mean(); wl=np.array([.107,.4465,.4465]); wA=wl; m_=.357; wN=(1-m_)*np.array([1.,0,0])+m_*wl   # thirds of round 5
def bt(g,perm=None):
    g=g.reshape(N,4,5,3); g=g/g.sum((2,3),keepdims=True); best=None
    for d in(0,1):
        h=g if d==0 else g.reshape(N,4,15)[:,:,::-1].reshape(N,4,5,3); o=h.sum(1)[:,4]; q=o+np.maximum(1-o.sum(1,keepdims=True),0)/3; q=q/q.sum(1,keepdims=True); a=3*(q@wA); b=3*(q@wN); z=pA*a+(1-pA)*b; a,b=a/z,b/z; L=A if perm is None else A[perm]; l=np.log(np.where(L,a,b)); r=pA*a; cl=(r*np.log(a)+(1-r)*np.log(b)).mean()
        if best is None or l.mean()>best[0]: best=(l.mean(),l.std()/N**.5,cl,d)
    return best
def line(lab,g):
    p=[bt(g,np.random.default_rng(s).permutation(N))[0] for s in range(5)]; b=bt(g); print(f'{lab:36s} block gain x1000 {1000*b[0]:6.1f} +- {1000*b[1]:.1f} claimed {1000*b[2]:5.1f} direction {b[3]} permuted {1000*np.mean(p):.1f}',flush=True)
if __name__=='__main__':
    jc=np.load('/home/user/work/exp_link/jclk.npz')
    for k in KS:
        if k==('mice2',4): continue
        g=np.load(f'/home/user/work/exp_link/clk1/clk_{k[0]}_{k[1]}.npy'); line(f'{k} SG {SG[k]} old',g)
