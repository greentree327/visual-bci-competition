# are Task-1 trials neighbours of the training characters' trials? group evidence agreement between days (Task-1 identities within a mouse are unknown across days -> use the grouping only: strongest link share)
import sys,numpy as np,torch; sys.argv=['full.py','none']; exec(open('full.py').read().split("KS=[(a,b_)")[0]); TS={'mice1':.8,'mice2':.8}
for mm,s in(('mice1',3),('mice2',4)):
    x=load(mm,s)[0]; y=load(mm,s,'t3')[0]; t=load(mm,s,'t1')[0]; n=len(x)+len(y); l=links(cum(np.concatenate([x,y,t])),mm).float()
    for lab,A,B in(('train->train',slice(0,n),slice(0,n)),('T1->T1',slice(n,None),slice(n,None)),('T1->train',slice(n,None),slice(0,n)),('train->T1',slice(0,n),slice(n,None))):
        q=l[A,B]; print(mm,s,f'{lab:13s} mean LR {q.exp().mean():.3f} share of pairs with log LR>7: {(q>7).float().mean()*1e6:.2f} per million, >8: {(q>8).float().mean()*1e6:.2f}',flush=True)
