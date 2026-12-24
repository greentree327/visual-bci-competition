"""BP on real recordings with chosen clocks; evidence on the left-out mice1 s4 (0-40 ms links). usage: cal.py LABEL clk(old|new|mix) [bp4 options]; env FILES=comma list of key=path (key mice1_1 .. or s5_mice1), ROUNDS=path"""
import os,sys,subprocess,numpy as np; from real import evid,clock; N=2748
def nclk(m,s): q=np.load(f'/home/user/work/swarm/g/best_round_{m}_{s}.npz')['q'].astype(np.float32).reshape(N,4,5); q/=q.sum(-1,keepdims=True); o=np.zeros((N,5,5),np.float32); o[:,:4]=np.log(q+1e-3); return o
def ck(key,f,kind):
    if kind=='none': return np.zeros((N,5,5),np.float32)
    if key.startswith('s5'): c=np.load(f.replace('.sync','')+'.clk.npy'); c=c[:,:,::-1] if key.endswith('mice1') else c; return np.concatenate([c,np.zeros((N,1,5),np.float32)],1).astype(np.float32)
    m,s=key.split('_'); a=clock((m,int(s))); 
    return a if kind=='old' else nclk(m,s) if kind=='new' else np.log((np.exp(a)+np.exp(nclk(m,s)))/2+1e-6)*(np.arange(5)[:,None]<4)
if __name__=='__main__':
    F=[x.split('=') for x in os.environ['FILES'].split(',')]; t=f'/dev/shm/b_cal{os.getpid()}'; np.stack([ck(k,f,sys.argv[2]) for k,f in F]).astype(np.float32).tofile(t+'.clk')
    r=subprocess.run(['./bp4','-mode','real','-files',','.join(f for _,f in F),'-clk',t+'.clk','-out',t+'.P','-t3','1','-noise','0']+(['-rounds',os.environ['ROUNDS']] if 'ROUNDS' in os.environ else [])+sys.argv[3:],check=True,capture_output=True,text=True).stdout.strip().split('\n')[-1]
    P=np.fromfile(t+'.P',np.float32).reshape(N,N); os.remove(t+'.P'); os.remove(t+'.clk'); o=''
    if os.environ.get('EV','1')=='1':
        o='left-out evidence %.0f +- %.0f, permuted %.0f'%evid(P,('mice1',4)); o+=' | P shrunk x.9 %.0f, x.8 %.0f, x.7 %.0f'%tuple(evid(P*f,('mice1',4))[0] for f in(.9,.8,.7))
    print(f'{sys.argv[1]:30s} {sys.argv[2:]} {o} | {r}',flush=True)
