"""Single-trial population power spectrum of spike times. A steady external rhythm with random phase per trial shows as a narrow peak even though the average response is flat."""
import numpy as np,torch; torch.set_num_threads(4); R='/home/user/data/official/'
fr=np.concatenate([np.arange(4,400,1.),np.arange(400,3000,2.)]); 
for m,U in(('mice1',134),('mice2',78)):
    for s in(1,4):
        d=np.load(R+f'train/{m}/session{s}.npz',allow_pickle=False); p=d['trial_ptr']; e=p[3000]; t=torch.tensor(d['spike_samples'][:e]/30000.,dtype=torch.float64); u=torch.tensor(d['unit_index'][:e].astype(np.int64)); tr=torch.tensor(np.repeat(np.arange(3000),np.diff(p[:3001]))); g=tr*U+u; P=[];PU=[]
        nu=torch.bincount(u,minlength=U).double(); k=torch.arange(3000*U)%U
        for f in fr:
            a=2*np.pi*f*t; c,sn=torch.cos(a),torch.sin(a); C=torch.bincount(g,c,3000*U).view(3000,U); S=torch.bincount(g,sn,3000*U).view(3000,U); C=C-C.mean(0); S=S-S.mean(0); PU.append(((C**2+S**2).sum(0)/nu).numpy()); P.append((((C.sum(1))**2+(S.sum(1))**2).sum()/len(t)).item())
        P=np.array(P); PU=np.array(PU); med=np.array([np.median(P[max(0,i-15):i+16]) for i in range(len(P))]); sd=1.48*np.median(np.abs(P/med-1)); z=(P/med-1)/sd; top=np.argsort(-z)[:8]; print(m,s,'population: strongest narrow peaks (Hz, power/local, z)',[(int(fr[i]),round(P[i]/med[i],3),round(z[i],1)) for i in top],'| power at 4,8,12,30,50,60,100 Hz',[round(P[np.argmin(abs(fr-q))],2) for q in(4,8,12,30,50,60,100)],flush=True)
        mu=np.array([np.median(PU[max(0,i-15):i+16],0) for i in range(len(PU))]); ru=PU/mu; zz=(ru-1)/np.sqrt(1/3000/1.); i,j=np.unravel_index(np.argsort(-zz.ravel())[:10],zz.shape); print('     units:',[(int(fr[a]),'u%d'%b,round(ru[a,b],2)) for a,b in zip(i,j)],flush=True)
