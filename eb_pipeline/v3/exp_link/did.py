"""Is the carry-over tied to the exact consecutive trials, or to the two characters? Order and links WITHOUT any late activity. For character pairs (a,b): late similarity of the trial pair with the best 0-40 ms link, minus the mean of the 9 trial pairs that use neither trial.
Compared at equal link score between pairs that the other seven recordings support and pairs that they do not. mode SH: order characters permuted (support meaningless)."""
import os,sys; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); torch.set_flush_denormal(True); TS={'mice1':.8,'mice2':.9}; N=2748; n=4*N; K=[(a,b) for a in('mice1','mice2') for b in(1,2,3,4)]; pri=np.log(5/N); RHO=0.
A={};D={}
for k in K:
    c=cum(load(*k)[0]); l=links(c,k[0],'l3s1').float(); L4=l.view(N,4,N,4).permute(0,2,1,3); A[k]=torch.log(.36+.04*L4.exp().sum((2,3))); mx,ix=L4.reshape(N,N,16).max(2); del l,L4
    U=UN[k[0]]; e=[]
    for a,z in((0,40),(40,250)): x=np.sqrt(c[...,z]-c[...,a]+.375).astype(np.float32).reshape(N,4,U); q=T((x-(x.sum(1,keepdims=True)-x)/3).reshape(n,U)); e.append((q-q.mean(0))/q.std(0))
    f=e[1]; y=f-e[0]@torch.linalg.solve(e[0].T@e[0]+2000*torch.eye(U),e[0].T@f); y=y/y.std(0); iC=torch.linalg.inv(.8*(f.T@f/n)+.2*torch.eye(U)); mx.fill_diagonal_(-9); a,b=torch.where(mx>3); D[k]=(a,b,mx[a,b],ix[a,b],f@iC,y); print(k,len(a),f'{time.time()-t0:.0f}s',flush=True)
S=sum(A.values()); al={}
for k in K:
    a,b,L,ix,f,y=D[k]; sim=torch.einsum('eir,ejr->eij',f.view(N,4,-1)[a],y.view(N,4,-1)[b]); r,c_=ix//4,ix%4; e=torch.arange(len(a)); best=sim[e,r,c_]; tot=sim.sum((1,2)); oth=(tot-sim[e,r].sum(1)-sim[e,:,c_].sum(1)+best)/9
    for lab in('real','permuted'):
        SS=S-A[k]
        if lab=='permuted': q=torch.randperm(N,generator=torch.Generator().manual_seed(5)); SS=SS[q][:,q]
        s=SS[a,b]; up=s>4.; dn=s<0.; B=((L-3)/.25).long().clamp(max=20); V=[];Wt=[];va=[]
        for v in(best,oth,best-oth):
            d=0;w=0;var=0
            for g in range(21):
                p,q_=up&(B==g),dn&(B==g)
                if p.sum()<3 or q_.sum()<3: continue
                m=p.sum().item(); d+=m*(v[p].mean()-v[q_].mean()).item(); var+=m*m*(v[p].var()/m+v[q_].var()/q_.sum()).item(); w+=m
            V.append(d/w); va.append(var**.5/w)
        al.setdefault((k[0],lab),[]).append((V,va,w)); print(k,f'{lab:9s} supported pairs {w}: best trial pair {V[0]:+.2f} +- {va[0]:.2f} | other trial pairs of the same characters {V[1]:+.2f} +- {va[1]:.2f} | difference {V[2]:+.2f} +- {va[2]:.2f}',flush=True)
for m,v in al.items(): i=np.array([1/x[1][2]**2 for x in v]); d=np.array([x[0][2] for x in v]); o=np.array([x[0][1] for x in v]); j=np.array([1/x[1][1]**2 for x in v]); print(m,'pooled: trial-specific %.2f +- %.2f | character-level %.2f +- %.2f'%((i*d).sum()/i.sum(),i.sum()**-.5,(j*o).sum()/j.sum(),j.sum()**-.5))
