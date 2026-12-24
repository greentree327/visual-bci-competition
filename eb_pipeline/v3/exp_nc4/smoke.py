import os,sys; os.environ.update(SIC_DATA='/home/user/data/official/',DEV='cpu',EP='1',NS2='1',GZ='1',GR='1',BS='512'); sys.path.insert(0,'.'); import torch; torch.set_num_threads(4); import nc,nc2,numpy as np
o=nc2.prep2('mice2','anscombe','r3'); print('rows',[x.shape for x in o[0]],'aux',o[1][0].shape,'tests',len(o[2]),o[2][0][0].shape,'trials',np.unique(o[3],return_counts=True),'nan',any(np.isnan(x).any() for x in o[0]))
x=o[0][3]; g=lambda a:((a[:,:10].mean(1)-a[:,:10].mean((0,1)))*(a[:,10:20].mean(1)-a[:,10:20].mean((0,1)))).mean()
# alignment check: do the unseen characters' means agree between sessions?
a,b=[o[0][s][2748:,:,0].mean(1).reshape(340,-1) for s in(0,1)]; a,b=[(q-q.mean(0))/np.linalg.norm(q-q.mean(0),axis=1,keepdims=True) for q in(a,b)]; C=a@b.T; print('same character across sessions, similarity %.3f, different %.3f, matched first %.3f'%(np.diag(C).mean(),(C.sum()-np.trace(C))/340/339,(C.argmax(1)==np.arange(340)).mean()))
