# lean Task-2 blend: current | gaze | + network | + fingerprint. usage: c2n.py MOUSE
src=open('/home/user/work/exp_gaze/c2.py').read(); exec(src.split("\ng={k:")[0]); GB='g1.5s' if m=='mice1' else 'g1'; D=[H]+([R] if m=='mice1' else [])
g=c0(torch.tensor(z[GB].astype(np.float32))); F6=torch.tensor(np.load(f'/home/user/work/exp_prev/fp_{m}.npz')['T2_6'].astype(np.float32)); fs=sorted(glob.glob(f'/home/user/work/exp_nc/dl/NC_{m}_*.npz'))
N1,N2=[c0(sum(torch.tensor(np.load(f)[key].astype(np.float32)) for f in fs)/len(fs)) for key in('tta','gaze')]
A={'current':[P,B]+D,GB:[g]+D,GB+'+early':[g]+D+[F6],GB+'+net':[g]+D+[N1],GB+'+netgaze':[g]+D+[N2],GB+'+netgaze+early':[g]+D+[N2,F6],'net alone':[N2]}
b=None
for k,ms in A.items():
    C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b
    print(m,f'{k:22s} nll {nll(C):.4f} top1 {(a==I).mean():.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],flush=True)
