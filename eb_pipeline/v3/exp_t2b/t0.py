from lib import *
g = glyphs(); print(g.shape, g.dtype)
ys = np.where(g.any((0,2)))[0]; xs = np.where(g.any((0,1)))[0]; print('ink bbox rows', ys.min(), ys.max(), 'cols', xs.min(), xs.max())
t=time.time(); F = image_features(g.astype(np.float32)); print(F.shape, time.time()-t)
F0 = np.load('/home/user/work/exp_t2/gabor_feat.npy'); print(np.abs(F-F0).max())
