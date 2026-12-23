# independent check of a finished zip: row ids, decodable 64x64 images, Task 1 unchanged, agreement with the intended characters and with v8. usage: check9.py ZIP T2VAR
import sys,csv,io,zipfile,base64,numpy as np; from PIL import Image
csv.field_size_limit(10**9); rd=lambda f:{r[0]:np.asarray(Image.open(io.BytesIO(base64.b64decode(r[1])))) for r in list(csv.reader(io.StringIO(zipfile.ZipFile(f).read('submission.csv').decode())))[1:]}
O='/home/user/visual-bci-competition/eb_pipeline/out/'; a=rd(sys.argv[1]); b=rd(O+'submission_v8.zip'); assert list(a)==list(b) and len(a)==30200 and all(x.shape==(64,64) and x.dtype==np.uint8 and x.max()>0 for x in a.values())
G=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128); W='/home/user/work/v9/'; J={}
for f in('jobs_t3.npz',f'jobs_t2_{sys.argv[2]}.npz'): z=np.load(W+f); J.update(zip(map(str,z['sid']),z['crisp']))
cor=lambda x,y:np.corrcoef(x.ravel().astype(float),y.ravel().astype(float))[0,1]
for t in('task1','task2','task3'):
    k=[s for s in a if t in s]; same=np.mean([np.array_equal(a[s],b[s]) for s in k]); gray=np.mean([len(np.unique(a[s]))>2 for s in k]); r=k[::23] if t!='task1' else []; print(t,len(k),'identical to v8 %.3f gray %.3f'%(same,gray),'' if not r else 'mean correlation with the chosen character %.3f'%np.mean([cor(a[s],G[J[s]]) for s in r]))
