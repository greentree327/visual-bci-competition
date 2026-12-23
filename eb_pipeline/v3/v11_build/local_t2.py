# render the Task-2 grey images locally (same code and settings as the GPU job). usage: local_t2.py I NW [LIMIT]; resumable, writes loc_t2_I.npz
import sys,time,os,numpy as np,torch; sys.path.insert(0,'.'); import img9 as R; I,NW=int(sys.argv[1]),int(sys.argv[2]); torch.set_num_threads(max(4//NW,1)); G=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32); J=R.load_jobs('jobs9_t2.npz'); rows=R.todo_rows(J)[I::NW]; f=f'loc_t2_{I}.npz'; done={}
if os.path.exists(f): z=np.load(f); done={int(r):(o,a,b) for r,o,a,b in zip(z['rows'],z['opt'],z['Eo'],z['Ec'])}
rows=[r for r in rows if r not in done]; rows=rows[:int(sys.argv[3])] if len(sys.argv)>3 else rows; t=time.time(); print(len(rows),'rows to do',flush=True)
for i in range(0,len(rows),4):
    q=rows[i:i+4]; idx,w,cr=R.job_args(J,q); idx,w=idx[:,:R.TOPK],w[:,:R.TOPK]; w=w/w.sum(1,keepdims=True); o,a,b=R.rows_b(G,idx,w,cr)
    for k,r in enumerate(q): done[r]=(o[k],a[k],b[k])
    if (i//4)%10==9 or i+4>=len(rows): ks=sorted(done); np.savez_compressed(f'tmp_{I}.npz',rows=ks,opt=np.stack([done[k][0] for k in ks]),Eo=[done[k][1] for k in ks],Ec=[done[k][2] for k in ks]); os.replace(f'tmp_{I}.npz',f); print(i+4,f'{time.time()-t:.0f}s','mean expected: image %.2f, character %.2f'%(np.mean([v[1] for v in done.values()]),np.mean([v[2] for v in done.values()])),flush=True)
