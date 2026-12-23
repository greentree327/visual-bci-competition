import os,sys; mode=sys.argv[1]; os.environ.update(DEV='cpu',BS='16',EP='1',NS2='1',GR='0',GZ='0',SIC_DATA='/home/user/data/official/')
import torch; torch.set_num_threads(2); import nc2; _r=torch.randperm; torch.randperm=lambda n,**k:_r(n,**k)[:32] if n==2748 else _r(n,**k)
import resource; nc2.run2(1,'t',mode); print('peak GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
