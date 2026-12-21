import sys; sys.argv=['x','none']
exec(open('/home/user/work/exp_enc2/verify/v4_blind.py').read().split("mode=sys.argv[1]")[0])
np.set_printoptions(precision=3,linewidth=200,suppress=True)
for m in ['mice1','mice2']:
    z=np.load(E+f's4blind_{m}.npz'); G=z['b5_shift'][:,:,4].astype(np.float32); own=z['b5_own']
    Zs=[load_tr(m,s,'b5') for s in (1,2,3)]; Y=np.stack([a.mean(1) for a in Zs]); res=Y-own[:3]; nv=np.mean([a.var(1,ddof=1).mean(0) for a in Zs],0); sig=nv/12
    tau2=np.maximum(np.mean([(res[a]*res[b]).mean(0) for a in range(3) for b in range(3) if a<b],0),0); Gn=tau2/(tau2+sig); rbar=res.mean(0)
    F=load_tr(m,4,'b5'); perm=np.random.default_rng(55).permutation(2748); Fp=F[perm]; x=Fp.mean(1); h=np.full(F.shape[-1],.013); LA=whit(Fp,h); LB=whit(Fp,h*(1-Gn)+.2*h)
    accA=np.zeros((7,7)); accB=np.zeros((7,7)); mlg=np.zeros((7,7))
    for i in range(7):
        for j in range(7):
            LL=LLm(G[i,j],x,LA); mlg[i,j]=torch.logsumexp(LL,1).mean().item(); accA[i,j]=(LL.argmax(1).numpy()==perm).mean()
            accB[i,j]=(LLm(G[i,j]+Gn*rbar,x,LB).argmax(1).numpy()==perm).mean()
    print(m,'blind s4: rows dy -3..3, cols dx -3..3'); print('marginal likelihood - max'); print(mlg-mlg.max()); print('top-1 A (encoder only)'); print(accA); print('top-1 B (residual transfer)'); print(accB)
    bi,bj=np.unravel_index(mlg.argmax(),mlg.shape); print(f'{m}: label-free pick ({bi-3:+d},{bj-3:+d}) A {accA[bi,bj]:.3f} B {accB[bi,bj]:.3f}; oracle-best A {accA.max():.3f} at {np.unravel_index(accA.argmax(),accA.shape)} B {accB.max():.3f} at {np.unravel_index(accB.argmax(),accB.shape)}; no shift A {accA[3,3]:.3f} B {accB[3,3]:.3f}',flush=True)
