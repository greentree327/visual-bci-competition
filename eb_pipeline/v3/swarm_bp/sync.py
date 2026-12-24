"""Add the sync-interval term in place to an int8 link file. usage: sync.py FILE mouse s [go.npy] a trial pairs with only one neighbour, so the LR is averaged with 1 (weight .5)"""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/swarm/d'); import cutlr; FIX='fix' in sys.argv; sys.argv=[x for x in sys.argv if x!='fix']; f,m,s=sys.argv[1:4]; N=2748; n=4*N
L,p,_=cutlr.cutlik([f'train/{m}/session{s}' if s!='5' else f'test/task2/{m}/session5']); A=cutlr.parts(L,p).astype(np.float32)
if len(sys.argv)>4: go=np.load(sys.argv[4]); A=A[(4*go[:,None]+np.arange(4)).ravel()]
D=np.load(f,mmap_mode='r+')
for i in range(0,n,1000): x=D[i:min(i+1000,n),:n]; w=np.maximum(A[i:min(i+1000,n)]@A.T,1e-3); e=np.round(10*(np.log(.5+.5*w)-(np.log(w) if FIX else 0))); D[i:min(i+1000,n),:n]=np.where(x<=-120,x,np.clip(x+e,-127,127)).astype(np.int8)
D.flush(); print(f,p.round(3))
