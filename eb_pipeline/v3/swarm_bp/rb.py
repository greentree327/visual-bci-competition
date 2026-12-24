"""BP on 7 real recordings with different clocks; judged by the left-out mice1 s4 (0-40 ms links only) and by the off trials of mice2 s4 (truth: round 5; the link file of mice2 s4 is built with unit 56 blanked)."""
import sys,os,subprocess,itertools,time,numpy as np; N=2748; m,s=('mice1',4); K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4) if (a,b)!=(m,s)]
from xr import SG; from bt import OFF; P5=np.array(list(itertools.permutations(range(5)))); TMP=f'/dev/shm/g_tmp'
def fm(q,p=1.): q=q.reshape(N,4,5,3).sum(3).astype(np.float32); q=q/q.sum(-1,keepdims=True); o=np.zeros((N,5,5),np.float32); o[:,:4]=p*np.log(q+1e-3); return o
old=lambda k:(lambda g:g if SG[k]>0 else g.reshape(N,4,15)[:,:,::-1])(np.load(f'/home/user/work/exp_link/clk1/clk_{k[0]}_{k[1]}.npy'))
new=lambda k:np.load(f'/dev/shm/g_fin_{k[0]}_{k[1]}.npy'); nou=lambda k:np.load('/dev/shm/g_fin24_no56.npy')
def evid(P):
    D=np.load(f'/dev/shm/g_base_{m}_{s}.npy',mmap_mode='r'); q=np.random.default_rng(0).permutation(N); P=np.clip(P,0,.999); Pq=np.zeros_like(P); Pq[np.ix_(q,q)]=P; o=[];c=[]; LT=np.exp(np.arange(-128,128)/10.).astype(np.float32)
    for a in range(0,N,200): x=LT[np.asarray(D[4*a:min(4*a+800,4*N),:4*N]).astype(np.int16)+128].reshape(-1,4,N,4).sum((1,3)); lr=.36+.04*x; w=slice(a,a+len(x)); o.append(np.log(1-P[w]+P[w]*lr).sum(1)); c.append(np.log(1-Pq[w]+Pq[w]*lr).sum(1))
    return np.concatenate(o),np.concatenate(c).sum()
def post(cl,M):   # exact per-character assignment posterior from clock + messages: N,5 items,5 rounds
    F=cl.astype(np.float64)+M; w=sum(F[:,P5[:,r],r] for r in range(5)); w=np.exp(w-w.max(1,keepdims=True)); w/=w.sum(1,keepdims=True); o=np.zeros((N,5,5))
    for r in range(5):
        for i in range(5): o[:,i,r]=w[:,P5[:,r]==i].sum(1)
    return o
def go(lab,cl,base=None,ex=()):
    t0=time.time(); np.stack(cl).tofile(TMP+'.clk'); files=','.join(f"/dev/shm/g_full{'z' if k==('mice2',4) else ''}_{k[0]}_{k[1]}.npy" for k in K); r=subprocess.run(['./bps','-mode','real','-files',files,'-clk',TMP+'.clk','-out',TMP+'.P','-assign',TMP+'.M','-it','10','-t3','1','-noise','0',*ex],check=True,capture_output=True,text=True).stdout.strip().split('\n')[-1]
    P=np.fromfile(TMP+'.P',np.float32).reshape(N,N); o,c=evid(P); M=np.fromfile(TMP+'.M',np.float32).reshape(len(K),N,5,2,5).sum(3).transpose(0,1,3,2); i=K.index(('mice2',4)); a,b=post(cl[i],0*M[i])[:,:4][OFF][:,4],post(cl[i],M[i])[:,:4][OFF][:,4]
    f=lambda x:'%.2f'%(np.log(5)+np.log(x+1e-3).mean()); al=[np.mean([ (q*np.log(q+1e-12)).sum(2)[:,:4].mean()+np.log(5) for q in [post(cl[j],h*M[j]) for j in range(len(K))]]) for h in(0,1)]
    print(f'{lab:46s} left-out evidence {o.sum():.0f} +- {o.std()*N**.5:.0f} permuted {c:.0f}'+('' if base is None else f' | change {(o-base).sum():+.0f} +- {(o-base).std()*N**.5:.0f}')+f' | off trials nats clock {f(a)} -> after links {f(b)} (median q {np.median(a):.2f}->{np.median(b):.2f}) | claimed nats all rec {al[0]:.2f}->{al[1]:.2f} | {r} {time.time()-t0:.0f}s',flush=True); os.remove(TMP+'.clk'); os.remove(TMP+'.P'); os.remove(TMP+'.M'); return o
if __name__=='__main__':
    O=[fm(old(k)) for k in K]; Nw=[fm(new(k)) for k in K]; i=K.index(('mice2',4)); no=[x for x in Nw]; no[i]=fm(nou(None)); O5=[x for x in O]; O5[i]=Nw[i]
    b=go('no clock',[0*x for x in O]); b=go('old clocks',O); go('new clocks, no unit 56',no,b); go('old clocks + unit 56 in mice2 s4',O5,b); go('new clocks + unit 56',Nw,b); go('mean of old and new + unit 56',[(x+y)/2 for x,y in zip(O5,Nw)],b)
