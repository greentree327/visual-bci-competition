import sys,csv,io,zipfile,base64,time,numpy as np,torch; from PIL import Image; import img9 as R; torch.set_num_threads(2); g=torch.tensor((np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32)); csv.field_size_limit(10**9); O='/home/user/visual-bci-competition/eb_pipeline/out/submission_'
rd=lambda f:dict(csv.reader(io.StringIO(zipfile.ZipFile(O+f+'.zip').read('submission.csv').decode()))); A,B=rd('v15'),rd('v18'); im=lambda D,s:np.asarray(Image.open(io.BytesIO(base64.b64decode(D[s])))).astype(np.float32)/255; rg=np.random.default_rng(3); t0=time.time(); tot=0;var=0
N=2748
for t,off,lab,n,w in(('t2',0,'T2 mice1',120,1/6),('t2',N,'T2 mice2',160,1/6),('t3',0,'T3 mice1',240,1/6),('t3',4*N,'T3 mice2',240,1/6)):
    J=R.load_jobs(f'jobs9_{t}.npz'); L=N if t=='t2' else 4*N; P=rg.permutation(L)[:n]+off; a=[];b=[]
    for c in np.array_split(P,n//8):
        k=np.stack([rg.choice(96,12,p=J['w'][i]/J['w'][i].sum()) for i in c]); X=g[torch.tensor(np.take_along_axis(J['idx'][c],k,1).astype(int))]; f=lambda D:R.fscore_b(torch.tensor(np.stack([im(D,str(J['sid'][i])) for i in c])),X,25).mean(1); a.append(f(A)); b.append(f(B))
    a,b=np.concatenate(a),np.concatenate(b); d=b-a; tot+=w*d.mean(); var+=w*w*d.var()/n; print(lab,'v15 %.2f v18 %.2f diff %+.2f +- %.2f'%(a.mean(),b.mean(),d.mean(),d.std()/n**.5),f'{time.time()-t0:.0f}s',flush=True)
print('leaderboard change by the new posterior %+.2f +- %.2f'%(tot,var**.5))
