import sys,time,numpy as np,torch,zipfile,csv,io,base64; from PIL import Image; sys.path.insert(0,'.'); import img9 as R; torch.set_num_threads(4)
G=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128); g=torch.tensor(G.astype(np.float32)); t=time.time()
x=R.fscore_b(g[:8],g[torch.arange(256).view(8,32)],40); print(x.shape if hasattr(x,'shape') else x,time.time()-t); U=np.load('/home/user/work/exp_t3/U.npy'); print(np.asarray(x)[0,:6]*1,U[0,:6])
