import os,sys; os.environ.update(DEV='cpu',EP='2',GR='0',GZ='0',ARMS=sys.argv[1],SEEDS3='0',SIC_DATA='/home/user/data/official/')
import torch; torch.set_num_threads(3); import nc3; _r=torch.randperm; torch.randperm=lambda n,**k:_r(n,**k)[:24] if n==2748 else _r(n,**k)
nc3.JOBS=[('mice2',sys.argv[1],0)]; nc3.run3(0,1,'t')
