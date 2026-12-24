import torch,time; torch.set_num_threads(1); torch.set_flush_denormal(True); N=2748
x=(torch.randn(3*N,N)*5).half(); c=time.process_time
def tm(l,f): t=c(); r=f(); print(l,round(c()-t,3),flush=True); return r
z=tm('slice float',lambda:x[1::3].float()); tm('exp',lambda:z.exp()); a=torch.rand(N,N); tm('mm',lambda:a@a); tm('mm.T',lambda:a.T@a); b=z.exp(); tm('mm exp',lambda:b.T@b); L=torch.rand(1024,3*N).half(); y=torch.rand(3*N,5); tm('half@',lambda:L.float()@y); tm('T@',lambda:L.float().T@torch.rand(1024,5)); tm('half mul',lambda:(L.float()*a[0,0])); w=(a*1e-30); tm('mm tiny',lambda:w@w); w=(a*1e-22);tm('mm denorm',lambda:w@w); tm('Lk loop',lambda:((L.float()*y[:1024,:1])*y[:,0]).view(-1,1,N,3).sum((1,3)))
