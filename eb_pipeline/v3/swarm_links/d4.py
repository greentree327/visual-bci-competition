import sys; exec(open('bl.py').read().split("\nif __name__")[0]); m='mice1'; SS={s:load_s(m,s) for s in(1,2,3)}; k=20; U=UN[m]
n=sum(len(SS[s][0].x) for s in SS); Cx=sum(SS[s][0].x.T@SS[s][0].x for s in SS)/n; Cy=sum(SS[s][0].y.T@SS[s][0].y for s in SS)/n; q=4*U
def wbas(C,nw): B=np.zeros((nw*U,nw*k),np.float32); [B.__setitem__((slice(w*U,w*U+U),slice(w*k,w*k+k)),pcs(C[w*U:w*U+U,w*U:w*U+U],k)) for w in range(nw)]; return B
for name,Px,Py in(('per-window PCs',wbas(Cx,7),wbas(Cy,6)),('joint PCs',np.concatenate([np.concatenate([pcs(Cx[:q,:q],k),np.zeros((3*U,k),np.float32)]),np.concatenate([np.zeros((q,k),np.float32),pcs(Cx[q:,q:],k)])],1),pcs(Cy,40))):
    X={s:SS[s][0].x@Px for s in SS}; Y={s:SS[s][0].y@Py for s in SS}; M={s:(lambda c:c[0]/c[1])(grad(SS[s][0],SS[s][1],X[s],Y[s])) for s in SS}; print(name,'products',[(a,b,round(float((M[a]*M[b]).sum()),3)) for a in SS for b in SS if b<a],flush=True)
    # double centred candidates within round: does the product survive?
    MC={}
    for s in SS:
        C=0;nn=0
        for I,J,W,pr in SS[s][1].p: E=(W-.5*(W.sum(1,keepdim=True)*torch.softmax(pr,1)+W.sum(0,keepdim=True)*torch.softmax(pr,0))).numpy(); x,y=X[s][I],Y[s][J]; x=x-x.mean(0); y=y-y.mean(0); C=C+x.T@(E@y); nn+=W.sum().item()
        MC[s]=C/nn
    print('   centred within round',[(a,b,round(float((MC[a]*MC[b]).sum()),3)) for a in SS for b in SS if b<a])
    Mt=(MC[1]+MC[2])/2
    for eta in(0,.05,.1,.2,.4): 
        v=[]; 
        for I,J,W,pr in SS[3][1].p: x,y=X[3][I],Y[3][J]; z=eta*torch.tensor(x@Mt@y.T); v.append(lossn(pr+z,W).item())
        print('   eta',eta,'gain on session 3 %.4f'%(np.mean(v)-base if eta else 0)) if eta else globals().__setitem__('base',np.mean(v))
    I,J,W,pr=SS[3][1].p[0]; z=torch.tensor(X[3][I]@Mt@Y[3][J].T); print('   sd of z over pairs %.3f; mean over sure pairs %.3f; largest |x| %.1f'%(z.std(),z[W>.8].mean(),np.abs(X[3]).max()))
