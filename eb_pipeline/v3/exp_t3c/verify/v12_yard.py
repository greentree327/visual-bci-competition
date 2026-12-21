# YARDSTICK ONLY (python -I): agreement of delivered `assign` with the public release's crisp T3 labels. Measurement only.
import csv, numpy as np
ref={}
for r in csv.DictReader(open('/home/user/kaggle_ds/release/predictions_index.csv')):
    if r['sample_id'].startswith('test_task3') and r['kind']=='index': ref[int(r['sample_id'].split('pic')[1])]=int(r['train_index'])
for d in ('/home/user/work/exp_t3c','/home/user/work/exp_t3b'):
    for m in ('mice1','mice2'):
        n=0;ag=0;t1=0;t20=0
        for s in range(1,5):
            z=np.load(f'{d}/t3_{m}_{s}.npz'); ids=z['ids']; a=z['assign']; LL=z['LL']
            rows=np.array([i for i,x in enumerate(ids) if int(x) in ref]); lab=np.array([ref[int(ids[i])] for i in rows]); rk=(LL[rows]>LL[rows,lab][:,None]).sum(1)
            n+=len(rows); ag+=(a[rows]==lab).sum(); t1+=(rk==0).sum(); t20+=(rk<20).sum()
        print(d.split('/')[-1],m,'crisp reference rows',n,'assign agreement %.3f  LL top1 %.3f top20 %.3f'%(ag/n,t1/n,t20/n))
