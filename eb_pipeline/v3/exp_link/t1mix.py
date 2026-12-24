"""Are Task-1 trials interleaved with the training trials? Compare link evidence between and within the two sets. Links are balanced over ALL trials together, so each trial's successor mass is shared out."""
import sys,numpy as np,torch; sys.argv=['full3.py','none']; exec(open('full3.py').read().split("KS=[(a,b_)")[0]); TS={'mice1':.8,'mice2':.9}; torch.set_flush_denormal(True)
for mm,s in(('mice1',2),('mice1',3),('mice2',4)):
    x=load(mm,s)[0]; y=load(mm,s,'t3')[0]; t=load(mm,s,'t1')[0]; a=len(x)+len(y); c=cum(np.concatenate([x,y,t])); n=len(c); l=links(c,mm,'l3s1')
    g=torch.cat([torch.arange(len(x))//4,10000+torch.arange(len(y)),20000+torch.arange(len(t))//20])
    for lab,A,B in(('train->train',(0,a),(0,a)),('T1->T1',(a,n),(a,n)),('T1->train',(a,n),(0,a)),('train->T1',(0,a),(a,n))):
        tot=0;m=0;h={5:0,6:0,7:0,8:0}
        for i in range(A[0],A[1],1000):
            j=min(i+1000,A[1]); q=l[i:j,B[0]:B[1]].float(); ok=(g[i:j,None]!=g[None,B[0]:B[1]]); q=q[ok]; tot+=q.exp().sum().item(); m+=len(q)
            for k in h: h[k]+=(q>k).sum().item()
        print(mm,s,f'{lab:13s} pairs {m/1e6:.0f}M mean LR {tot/m:.3f} per million:',' '.join(f'>{k}: {v/m*1e6:.2f}' for k,v in h.items()),flush=True)
    del l
    f=lambda u,v:np.sqrt(c[...,v]-c[...,u]+.375); r=lambda z:(z[:len(x)].mean(0),z[a:].mean(0),z[:a].std(0))
    A,B,S=r(f(0,250)); print('   mean rate per unit, T1 minus train in single-trial sd: rms %.3f'%(((A-B)/S)**2).mean()**.5,flush=True)
