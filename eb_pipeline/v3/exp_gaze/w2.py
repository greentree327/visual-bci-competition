# final Task-2 recipes: weights from the session-4 proxy (cross-fitted score, mean weights)
src=open('/home/user/work/exp_gaze/c2n.py').read(); exec(src.split("\nA={")[0])
P0={'mice1':'g1.5s','mice2':'g1'}[m]
for k,ms in {'v9':[g,H,N2],'v9+early':[g,H,N2,F6]}.items():
    C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; print(m,k,'nll %.4f top1 %.4f OCF %.2f'%(nll(C),(a==I).mean(),o.mean()),'w',[round(x,4) for x in w.tolist()],flush=True)
