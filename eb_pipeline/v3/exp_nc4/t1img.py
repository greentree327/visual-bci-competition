"""Pictures of the 340 unseen characters from OUR OWN Task-1 answers (submission zip), one common numbering for all recordings. writes t1.npz: img (340,512) packed bits, map_{mouse}_{session} (340,) = class of every Task-1 group"""
import sys,zipfile,csv,io,base64,numpy as np; from PIL import Image; csv.field_size_limit(10**9); ZIP,ROOT,OUT=sys.argv[1:4]
z=zipfile.ZipFile(ZIP); r=csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))); h=next(r); P={}
for x in r:
    if x[0].startswith('test_task1'): P[x[0]]=np.asarray(Image.open(io.BytesIO(base64.b64decode(x[1].split(',')[-1]))).convert('L'))
G={}; lev=set()
for m in('mice1','mice2'):
    for s in range(1,5):
        d=np.load(f'{ROOT}test/task1/{m}/session{s}.npz',allow_pickle=False); a=np.stack([P[str(i)] for i in d['sample_ids']]); lev|=set(np.unique(a).tolist()); G[m,s]=(a>=128).reshape(340,-1)
print('columns',h,'gray levels',len(lev)); ref=G['mice1',1]; pk=lambda a:[x.tobytes() for x in np.packbits(a,1)]; out={}
from collections import Counter; cnt=Counter(k for a in G.values() for k in set(pk(a))); print('different pictures over all recordings',len(cnt),'seen in all 8:',sum(v==8 for v in cnt.values()),'distinct per recording',[len(set(pk(a))) for a in G.values()])
from scipy.optimize import linear_sum_assignment as H
f=lambda a:a.astype(np.float32)
for k,a in G.items(): F1=2*f(a)@f(ref).T/(a.sum(1)[:,None]+ref.sum(1)[None]); i,j=H(-F1); out['map_%s_%d'%k]=j.astype(np.int16); print(k,'matched exactly',int((F1[i,j]>.9999).sum()),'worst overlap %.2f'%F1[i,j].min())
# majority picture per class
im=np.zeros((340,4096),bool)
for c in range(340): v=Counter(pk(np.stack([G[k][np.where(out['map_%s_%d'%k]==c)[0][0]] for k in G]))); im[c]=np.unpackbits(np.frombuffer(v.most_common(1)[0][0],np.uint8)).astype(bool)
tr=(np.load(ROOT+'train/pictures.npz',allow_pickle=False)['images']>=128).reshape(2748,-1); print('distinct classes',len(set(pk(im))),'also among the training pictures',len(set(pk(im))&set(pk(tr))),'mean ink new %.0f train %.0f'%(im.sum(1).mean(),tr.sum(1).mean())); np.savez_compressed(OUT,img=np.packbits(im,1),**out)
