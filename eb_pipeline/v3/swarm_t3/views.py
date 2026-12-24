import sys,numpy as np,torch,os
sys.argv=['x']; os.chdir('/home/user/work/exp_link')
exec(open('/home/user/work/exp_nc/c3n.py').read().split("for q in A_:")[0]); torch.set_num_threads(1); fz=lambda a:c0(torch.tensor(np.asarray(a).astype(np.float32))); out={}
for m,s in(('mice1',3),('mice2',3),('mice1',0),('mice2',0)):
    z=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_proxy.npz'); H_=fz(np.load(f'/home/user/work/exp_dec/dl/userfin1/C_viewens_{m}.npy',allow_pickle=False)[{0:0,3:1}[s]]); Ng=fz(np.load(f'/home/user/work/exp_nc/dl/N_r3_{m}.npz',allow_pickle=False)[f'T3r3_{s}_gaze']); P1=fz(z['g1s' if m=='mice1' else 'none']); V=[P1,H_,Ng]
    C,w=cf(V); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; print(m,s+1,'nll %.4f OCF %.2f'%(nll(C),U[a,I].mean()),w.tolist(),flush=True); np.save(f'/dev/shm/f_V3_{m}_{s+1}.npy',torch.stack(V).half().numpy())
