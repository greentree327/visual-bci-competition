# sample: expected score under the new evidence of (a) the image already in v8 / the v9 Task-2 render, (b) the new character
import sys,time,numpy as np,torch,zipfile,csv,io,base64; from PIL import Image; sys.path.insert(0,'.'); import img9 as R; torch.set_num_threads(4); csv.field_size_limit(10**9)
O='/home/user/visual-bci-competition/eb_pipeline/out/'; pred=dict(list(csv.reader(io.StringIO(zipfile.ZipFile(O+'submission_v8.zip').read('submission.csv').decode())))[1:]); dec=lambda s:np.asarray(Image.open(io.BytesIO(base64.b64decode(pred[s])))).astype(np.float32)/255
G=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32); g=torch.tensor(G); rng=np.random.default_rng(0); r9=np.load('../v9/r_t2_v9.npz'); r9i={str(s):k for k,s in enumerate(r9['sid'])}; ro={k:r9[k] for k in('opt','Eo','Ec')}; out=[]; t=time.time()
for f,task in(('jobs9_t3.npz','t3'),('jobs9_t2.npz','t2')):
    J=R.load_jobs(f); old=np.load('../v9/jobs9_t3.npz' if task=='t3' else '../v9/jobs_t2_v9.npz'); n=len(J['sid']); assert (old['sid']==J['sid']).all(); half=n//2
    for c in range(2):
        rows=rng.choice(np.arange(c*half,(c+1)*half)[J['maxp'][c*half:(c+1)*half]<.4],112,False)
        for q in rows.reshape(-1,8):
            idx=J['idx'][q][:,:32].astype(int); w=J['w'][q][:,:32]; w=w/w.sum(1,keepdims=True); T=g[torch.tensor(idx)]
            im=[]; gray=[]
            for k in q:
                s=str(J['sid'][k])
                if task=='t2': z=r9i[s]; u=ro['Eo'][z]-ro['Ec'][z]>1; x=ro['opt'][z].astype(np.float32)/255 if u else G[int(old['crisp'][k])]
                else: x=dec(s); u=((x>0)&(x<1)).any()
                im.append(x); gray.append(u)
            a=(R.fscore_b(torch.tensor(np.stack(im)),T,40)*w).sum(1); b=(R.fscore_b(g[torch.tensor(J['crisp'][q].astype(int))],T,40)*w).sum(1)
            for i,k in enumerate(q): m={int(x):float(y) for x,y in zip(old['idx'][k],(np.exp(-old['q8'][k].astype(np.float32)/255*13.9) if 'q8' in old.files else old['w'][k]/old['w'][k][0]))}; so=sum(m.values()); ov=sum(min(m.get(int(x),0)/so,float(y)) for x,y in zip(J['idx'][k],J['w'][k]/J['w'][k].sum())); out.append((task=='t3',c,gray[i],J['maxp'][k],ov,a[i],b[i]))
        A=np.array([o for o in out if o[0]==(task=='t3') and o[1]==c],float); gr=A[:,2]>0; print(task,'mice%d'%(c+1),'existing image is grey %.2f | expected: existing %.2f, new character %.2f, best of both %.2f'%(gr.mean(),A[:,5].mean(),A[:,6].mean(),np.maximum(A[:,5],A[:,6]).mean()),'| rule overlap>t:',{t_:round(np.where(gr&(A[:,4]>t_),A[:,5],A[:,6]).mean(),2) for t_ in(0,.2,.3,.4,.5,.6,.7,.8)},f'{time.time()-t:.0f}s',flush=True)
np.save('fb1.npy',np.array(out,float))
