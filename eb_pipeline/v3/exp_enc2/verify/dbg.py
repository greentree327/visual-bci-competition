import sys; sys.argv=['x','mice2','0','0','0.01']
src=open('v3_gabor.py').read().split("for nm,(tr,te) in")[0]; exec(src)
Zs=[]
for s in range(1,5):
    d=np.load(O+f'train_{m}_{s}.npz'); o=np.argsort(d['y'],kind='stable'); F=feat(d['X'][o]).reshape(2748,4,-1); F=(F-F.mean((0,1)))/(F.std((0,1))+1e-6); Zs.append(F)
def fev(P,Z):
    a=Z[:,:2].mean(1); b=Z[:,2:].mean(1); sig=((a-a.mean(0))*(b-b.mean(0))).mean(0); return 1-((P-a)*(P-b)).mean(0).sum()/sig.sum()
Dtr=dense(IMG[A]); Dte=dense(IMG[B]); Ftr=samp(Dtr,0,0); Fte=samp(Dte,0,0); print('feat',Ftr.shape, 'std by channel',Ftr.reshape(len(A),17,-1).std((0,2)))
for std in (0,):
    mu=Ftr.mean(0); sd=Ftr.std(0)+1e-3 if std else 1; a=(Ftr-mu)/sd; b=(Fte-mu)/sd; K=(a@a.T).double(); ev,V=torch.linalg.eigh(K); Kt=(b@a.T).double()
    Yt=torch.tensor(Y[:,A].transpose(1,0,2).reshape(len(A),-1),dtype=torch.float64)
    for lam in (1,3,10,30,100):
        al=V@((V.T@Yt)/(ev[:,None]+lam*K.diagonal().mean())); P=(Kt@al).numpy().reshape(len(B),4,-1)
        print('std',std,'lam',lam,'FEV per session',[round(float(fev(P[:,s],Zs[s][B])),3) for s in range(4)],flush=True)
