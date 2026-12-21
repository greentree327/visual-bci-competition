# repeat-3-blind: (1) checkpoints say REPX=3; (2) memorisation signature: t_r = mean over chars,dims of P * (z_r - mean of other repeats).
#   model trained on mean of repeats K memorises a*mean_{K} noise -> K={0,1,2}: t_3 = -a s2/3, t_0..2 = +a s2/9 ; K=all: t_r = 0 ; cross-fitted: 0
# (3) recompute held-out-repeat-3 FEV and single-trial 2748-way top-1 with own code.
import numpy as np, torch, glob
torch.set_num_threads(1); G='/home/user/work/exp_gpu/'; W='/home/user/work/'
for f in sorted(glob.glob(G+'dl/siclink-enc-blind/models/*.pt')):
    d=torch.load(f,weights_only=False); st=d['state']
    print(f.split('/')[-1],'SKIP',d['cfg']['SKIP'],'REPX',d['cfg']['REPX'],'fold',d['fold'],'ep',d['ep'],'curve len',len(d['curve']),
          '| th[:,3]',st['th'][:,3].abs().max().item(),'th1[:,3]',st['th1'][:,3].abs().max().item(),'dW[3]',st['dW'][3].abs().max().item(),'b1[3]',st['b1'][3].abs().max().item(),'b[3]',st['b'][3].abs().max().item(),'g[3]-1',(st['g'][3]-1).abs().max().item(),
          '| dW[0] max',round(st['dW'][0].abs().max().item(),3),'th[:,0]',[round(v,2) for v in st['th'][:,0].flatten().tolist()])
for m in ('mice1','mice2'):
    for h in ('b5','w4'):
        Z=np.load(W+f'exp_enc/zc/Z_{m}_{h}.npy').astype(np.float64)
        src={'rep3blind':np.load(G+f'rep3blind_{m}.npz')[h+'_in'],'rep3blind a48':np.load(G+f'rep3blind_{m}.npz')[h+'_in_a48'],'rep3blind b64':np.load(G+f'rep3blind_{m}.npz')[h+'_in_b64'],'in_ (all repeats)':np.load(G+f'in_{m}.npz')[h+'_in'],'cross-fitted cf':np.load(G+f'pred_{m}.npz')[h+'_cnn2_cf'],
             'exp_enc3 rep3blind':np.load(W+f'exp_enc3/rep3blind_{m}.npz')[h+'_in']}
        for name,P in src.items():
            P=P.astype(np.float64); t=np.zeros((4,4)); fv=[]; acc=[]; mse=np.zeros((4,4))
            for s in range(4):
                z=Z[s]
                for r in range(4):
                    oth=z[:,[q for q in range(4) if q!=r]].mean(1); t[s,r]=(P[s]*(z[:,r]-oth)).mean(); mse[s,r]=((P[s]-z[:,r])**2).mean()
                nv1=z.var(1,ddof=1).mean(0); sv=(z.mean(1).var(0)-nv1/4).sum(); fv.append(1-(((P[s]-z[:,3])**2).mean(0)-nv1).sum()/sv)
                if name in('rep3blind','in_ (all repeats)','exp_enc3 rep3blind'):
                    r_=(z[:,:3]-z[:,:3].mean(1,keepdims=True)).reshape(-1,z.shape[-1]); C=r_.T@r_/(2748*2); C=0.5*C+0.5*np.diag(np.diag(C)); L=np.linalg.cholesky(np.linalg.inv(C))
                    x=torch.tensor(z[:,3]@L); tt=torch.tensor(P[s]@L); acc.append((torch.cdist(x,tt).argmin(1)==torch.arange(2748)).float().mean().item())
            tm=t.mean(0)*1e3
            print(f'{m} {h} {name:20s} t_r x1e3 (r=0..3) '+' '.join('%+.3f'%v for v in tm)+f' | t_012 - t_3 = {tm[:3].mean()-tm[3]:+.3f} | mse to repeat r '+' '.join('%.4f'%v for v in mse.mean(0))+f' | rep3 FEV {np.mean(fv):.3f} ['+' '.join('%.3f'%v for v in fv)+']'+(f' | top1 {np.mean(acc):.4f} ['+' '.join('%.3f'%v for v in acc)+']' if acc else ''),flush=True)
