"""Boundary correction of the link model: low-rank map from the previous TRIAL's last activity to what the network's linear part misses in the first 40 ms of the next trial, learned on probable real links. Writes TC_{mouse}_{sessions}.pt"""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); N=2748; n=4*N; st=lambda z:(z-z.mean(0))/(z.std(0)+.05)
for m in('mice1','mice2'):
    z=np.load(f'MA_{m}.npz'); w=T(z['w']); iR=T(z['iR']); L=torch.linalg.cholesky(iR); Li=torch.linalg.inv(L); X={};Y={};O={}
    for s in(1,2,3,4): c=cum(load(m,s)[0]); X[s]=st(T(F(c,250,list(z['eh']),-1))); Y[s]=st(T(F(c,0,list(z['ey']),1))); O[s]=[torch.tensor(np.load(f'ol_{m}_{s}.npz')[k]) for k in'ijw']
    for tr in((1,2,3),(1,2,3,4)):
        _,_,vt=torch.linalg.svd(sum(X[q].T@X[q] for q in tr)); V=vt[:80].T; sd=torch.cat([X[q]@V for q in tr]).std(0); C={}
        for q in tr:
            i,j,ww=O[q]; f=X[q]@V/sd; r=(Y[q]-0)@L-0; p=(X[q]@w)@L; e=r[j]-p[i]; e=e-(ww[:,None]*e).sum(0)/ww.sum(); fi=f[i]; fi=fi-(ww[:,None]*fi).sum(0)/ww.sum(); C[q]=((fi*ww[:,None]).T@e,(ww*ww).sum(),ww.sum())
        tot=sum(a for a,_,_ in C.values()); W2=sum(b for _,b,_ in C.values()); u,sv,v=torch.linalg.svd(tot/W2,full_matrices=False)
        # cross-recording consistency of the learned directions
        cons=[]
        for q in tr: a=sum(C[x][0] for x in tr if x!=q); uu,_,vv=torch.linalg.svd(a,full_matrices=False); cons.append(((uu[:,:5]*(C[q][0]@vv[:5].T)).sum(0)/C[q][1]**.5))
        print(m,tr,'singular values',sv[:6].numpy().round(2),'| directions of the other recordings, z in the left-out one',torch.stack(cons).mean(0).numpy().round(1),flush=True)
        torch.save(dict(M=(V/sd)@((u[:,:5]*sv[:5])@v[:5])@Li,w=w,iR=iR),f"TC_{m}_{''.join(map(str,tr))}.pt")
