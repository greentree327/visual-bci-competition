import zipfile,csv,io,base64,numpy as np
from PIL import Image
csv.field_size_limit(10**9); O='/home/user/visual-bci-competition/eb_pipeline/out/submission_v'
r=lambda v:dict(list(csv.reader(io.StringIO(zipfile.ZipFile(O+v+'.zip').read('submission.csv').decode())))[1:])
a,b=r('7'),r('8')
for t in('task1','task2','task3'): k=[s for s in b if t in s]; print(t,len(k),'changed vs v7',sum(a[s]!=b[s] for s in k))
im=np.stack([np.asarray(Image.open(io.BytesIO(base64.b64decode(v)))) for v in b.values()]); print(im.shape,im.dtype,'blank',(im.max((1,2))==0).sum(),'min peak',im.max((1,2)).min())
