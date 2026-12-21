# YARDSTICK ONLY (run with python -I): agreement of saved real-test LLs with the public release's crisp T3 labels. Never used as labels/targets.
import csv, sys, numpy as np
ref={}
for r in csv.DictReader(open('/home/user/kaggle_ds/release/predictions_index.csv')):
    if r['sample_id'].startswith('test_task3') and r['kind']=='index': ref[int(r['sample_id'].split('pic')[1])]=int(r['train_index'])
for d in sys.argv[1:]:
    tot=[]; 
    for m in ('mice1','mice2'):
        for s in range(1,5):
            z=np.load(f'{d}/t3_{m}_{s}.npz'); LL=z['LL']; ids=z['ids']; a=z['assign'] if 'assign' in z.files else z['mbr_hung']
            rows=np.array([i for i,x in enumerate(ids) if int(x) in ref]); lab=np.array([ref[int(ids[i])] for i in rows])
            rk=(LL[rows]>LL[rows,lab][:,None]).sum(1); tot.append([(rk==0).sum(),(rk<5).sum(),(rk<20).sum(),(a[rows]==lab).sum(),len(rows),z['maxp'].mean()])
    t=np.array(tot,float); n=t[:,4].sum()
    print(d,'rows',int(n),'top1 %.3f top5 %.3f top20 %.3f assign-agree %.3f'%tuple(t[:,:4].sum(0)/n),'| mice1 top1 %.3f mice2 top1 %.3f'%(t[:4,0].sum()/t[:4,4].sum(),t[4:,0].sum()/t[4:,4].sum()),'| mean maxp mice1 %.4f mice2 %.4f'%(t[:4,5].mean(),t[4:,5].mean()))
