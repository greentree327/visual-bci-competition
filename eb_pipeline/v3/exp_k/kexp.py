"""How many candidates should the expected-score image optimiser use? arms K=32 (current), 96, 192; expectations of every image under the top-192 weights. usage: main JOBS OUT | worker I NW JOBS OUT"""
import os,sys,time,subprocess; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,torch,imggpu as I
KS=(32,96,192); LIM=int(os.environ.get('LIM',0))
def run(i,nw,jobs,out):
    I.set_device('cuda' if torch.cuda.is_available() else 'cpu'); G=(np.load(I.find_pictures(),allow_pickle=False)['images']>=128).astype(np.float32); J=np.load(jobs,allow_pickle=False); rows=np.arange(len(J['true'])); rows=rows[np.random.default_rng(0).permutation(len(rows))]; rows=rows[:LIM] if LIM else rows; rows=rows[i::nw]
    cap=6144 if I.DEV.type=='cuda' else 192; W=J['w'].astype(np.float64); ID=J['idx'].astype(np.int64); n=len(rows); A=len(KS)+1; im=np.zeros((A,n,64,64),np.uint8); im[0]=G[J['crisp'][rows].astype(int)]*255; ex=np.zeros((A,n)); e32=np.zeros((A,n)); tr=np.zeros((A,n)); t0=time.time()
    ten=lambda a:torch.as_tensor(a,dtype=torch.float32,device=I.DEV)
    for k,Kc in enumerate(KS,1):
        B=max(cap//Kc,1)
        for a in range(0,n,B):
            r=rows[a:a+B]; w=W[r,:Kc]; w=w/w.sum(1,keepdims=True); T=G[ID[r,:Kc]]; x=(T*w[:,:,None,None]).sum(1); x=x/np.maximum(x.max((1,2),keepdims=True),1e-6); im[k,a:a+B]=I.finish(I.optimise_b(ten(T),ten(w),x,I.ROUNDS,I.STEPS,I.LR,I.REG_ITERS),I.POWER)
        print(f'worker {i} K={Kc} images done {time.time()-t0:.0f}s',flush=True)
    for k in range(A):
        B=max(cap//192,1)
        for a in range(0,n,B):
            r=rows[a:a+B]; x=ten(im[k,a:a+B]/255.); s=I.fscore_b(x,ten(G[ID[r]]),I.GATE_ITERS); w=W[r]; ex[k,a:a+B]=(s*w).sum(1); q=w[:,:32]; e32[k,a:a+B]=(s[:,:32]*q).sum(1)/q.sum(1); tr[k,a:a+B]=I.fscore_b(x,ten(G[J['true'][r].astype(int)][:,None]),60)[:,0]
        print(f'worker {i} scored {k} {time.time()-t0:.0f}s',flush=True)
    np.savez_compressed(out+f'/part{i}.npz',rows=rows,im=im,ex=ex,e32=e32,tr=tr,cell=J['cell'][rows],mass=W[rows].sum(1))
if sys.argv[1]=='worker': run(int(sys.argv[2]),int(sys.argv[3]),*sys.argv[4:6])
else:
    ng=torch.cuda.device_count(); nw=max(ng,1); assert ng or LIM,'no GPU'; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),'worker',str(i),str(nw),*sys.argv[2:4]],env=dict(os.environ,PYTHONUNBUFFERED='1',**({'CUDA_VISIBLE_DEVICES':str(i)} if ng else {}))) for i in range(nw)]; rc=[p.wait() for p in ps]; print('rc',rc,flush=True); assert not any(rc)
