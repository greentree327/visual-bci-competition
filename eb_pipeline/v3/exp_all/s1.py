# older held-out scores on top of the v9 blend (Task 2, session 4). Main comparison fixed beforehand: + mean of the three learned-matching nets. usage: s1.py MOUSE
import sys; m=sys.argv[1]; sys.argv=['c2n.py',m]
exec(open('/home/user/work/exp_gaze/c2n.py').read().split("\nA={")[0]); L_=lambda f:c0(torch.tensor(np.load('/home/user/work/exp_lm/'+f,allow_pickle=False).astype(np.float32)))
a,b_,w4=L_(f'L_{m}_both_0_900.npy'),L_(f'E_{m}_b5_both_1_1500.npy'),L_(f'E_{m}_w4_both_0_1500.npy'); LM=c0((a+b_)/4+w4/2); V=[g,H,N2]; b=None
for k,ms in {'v9':V,'+ learned matching':V+[LM],'+ real-trial decoder':V+[R],'+ matching + decoder':V+[LM,R],'+ no-gaze pipeline':V+[P,B],'+ everything':V+[LM,R,P,B],'+ everything + early':V+[LM,R,P,B,F6]}.items():
    C,w=cf(ms); q=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[q,I]; b=o if b is None else b
    print(m,f'{k:24s} nll {nll(C):.4f} top1 {(q==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],flush=True)
