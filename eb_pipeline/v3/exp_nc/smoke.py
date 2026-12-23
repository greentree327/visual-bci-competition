# CPU smoke test: one epoch, 4 batches
import os,sys; os.environ.update(DEV='cpu',BS='16',EP='1',NS='1',NJ='2',GR='0',GZ='0',SIC_DATA='/home/user/data/official/')
import torch; torch.set_num_threads(2); import nc; _r=torch.randperm; import v10parts as V
nc.SH={k:v for k,v in nc.SH.items()}; nc.JOBS=[('mice2','pow75',0)]
torch.randperm=lambda n,**k:_r(n,**k)[:32] if n==2748 else _r(n,**k)
import resource; _p=nc.prep
def prep(*a):
    o=_p(*a); print('prep peak GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,flush=True); return o
nc.prep=prep; nc.run(0,1,'t'); print('total peak GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
