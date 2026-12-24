import sys,os; m=sys.argv[1]; sys.argv=['c2n.py',m]
exec(open('/home/user/work/exp_gaze/c2n.py').read().split("\nA={")[0]); torch.set_num_threads(1)
C,w=cf([g,H,N2]); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; print(m,'nll %.4f OCF %.2f'%(nll(C),U[a,I].mean()),w.tolist()); np.save(f'/dev/shm/f_V2_{m}.npy',torch.stack([g,H,N2]).half().numpy())
