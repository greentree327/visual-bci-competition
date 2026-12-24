"""Production run of the contrastive network (all four sessions) and a repeat-blind Task-3 proxy.
usage: main OUT MODE | worker I OUT MODE.   MODE real: train on all repeats, score session 5 (Task 2) and the 4 Task-3 blocks.  MODE r3: train on repeats 0-2, score repeat 3 of sessions 1-4 (row = character).
Each worker handles one mouse and writes the sum of the per-network scores (+ count), rewritten after every network."""
import nc; from nc import *
SH4={'mice1':[(.25,-3.18),(1.70,-1.06),(-2.19,2.81),(.03,1.53)],'mice2':[(-2.19,.72),(2.46,-1.00),(-.46,.27),(.11,-.20)]}     # learned glyph positions (dy,dx), sessions 1-4
NS2=int(os.environ.get('NS2',4)); MB=int(os.environ.get('MB',10**6))
T1=np.load(H+'t1.npz',allow_pickle=False)
def feats(f,U,arm):
    d=dict(np.load(ROOT+f,allow_pickle=False)); x=V._raised_cos_per_trial(d,U,np.linspace(38.,245.,12),24.); x=np.sqrt(x+.375) if arm=='anscombe' else (x+.1)**.75; p=np.sqrt(V._bin_per_trial(d,U,[0.,18.,35.])+.375); a=V.extract_fine_spike_tensors(d,U)[1]
    if 'target' in d: o=np.argsort(d['target'],kind='stable'); assert (d['target'][o].reshape(N,4)==np.arange(N)[:,None]).all(); ids=None
    else: o=np.arange(len(x)); ids=d['sample_ids']; G_=len(ids); assert (np.diff(d['group_ptr'])==len(x)//G_).all()
    return [q[o].reshape(N if ids is None else len(ids),-1,*q.shape[1:]).astype(np.float32) for q in(x,p,a)]+[ids]
def prep2(m,arm,mode):
    U=MICE[m]; tr=[feats(f'train/{m}/session{s}.npz',U,arm) for s in range(1,5)]
    if mode=='r3': te=[[q[:,3:] for q in t[:3]]+[None] for t in tr]; tr=[[q[:,:3] for q in t[:3]] for t in tr]
    else: te=[feats(f'test/task2/{m}/session5.npz',U,arm)]+[feats(f'test/task3/{m}/session{s}.npz',U,arm) for s in range(1,5)]
    nt=len(te); te=te+[feats(f'test/task1/{m}/session{s}.npz',U,arm) for s in range(1,5)]; out=[]
    for t in te: X,xt=V.preprocess_train_and_test_cross_day([q[0] for q in tr],[q[1] for q in tr],t[0],t[1]); out.append((xt,V.zscore_session(t[2])[0],t[3]))
    W=V.fit_unit_spatial_whitener(X); mk=lambda y:V.make_dual_channel_neural(y,W); X=[mk(x) for x in X]; A=[V.zscore_session(q[2])[0] for q in tr]; R0=X[0].shape[1]; pad=lambda y:y[:,np.arange(20)%R0]
    XT,AT=[],[]
    for s in range(4):      # rows 0..2747 = known characters (padded to 20 trials), then the 340 unseen characters of Task 1 in one common numbering
        x,a,_=out[nt+s]; o=np.argsort(T1[f'map_{m}_{s+1}']); XT.append(np.concatenate([pad(X[s]),mk(x[o])])); AT.append(np.concatenate([pad(A[s]),a[o]]))
    return XT,AT,[(mk(x),a,i) for x,a,i in out[:nt]],np.r_[np.full(N,R0),np.full(len(XT[0])-N,20)]
def run2(i,out,mode):
    dev=torch.device(DEV); m=list(MICE)[i]; img=(np.load(ROOT+'train/pictures.npz',allow_pickle=False)['images']/255.).astype(np.float32)[:,None]; im2=np.concatenate([img,np.unpackbits(T1['img'],axis=1).reshape(-1,1,64,64).astype(np.float32)]); O=table((im2>=.5).astype(np.float32),dev); fe=V.DifferentiableGaborDoG(2,True).to(dev); r=torch.tensor(img).to(dev)
    sh=np.array(SH4[m],np.float32); sh=sh-sh.mean(0); acc={}; n=0; T=.5; f=lambda v:torch.tensor(float(v),device=dev); ar=torch.arange(N,device=dev); names=['T3r3_%d'%s for s in range(4)] if mode=='r3' else ['T2']+['T3_%d'%s for s in range(4)]
    data={a:prep2(m,a,mode) for a in('anscombe','pow75')}
    for s in range(NS2):
        for arm in('anscombe','pow75'):
            t=time.time(); X,A,te,nr=data[arm]; net=V.train_neuroclip(im2,fe,X,A,sh,O,nrep=nr,epochs=EP,batch_size=int(os.environ.get('BS',256)),seed=9500+13*s+7*i+(100 if mode=='r3' else 0),device=DEV); tt=time.time()-t; rep={}
            with torch.no_grad():
                sc=float(net.logit_scale.exp().clamp(max=50)); amp=lambda:torch.autocast('cuda',dtype=torch.float16)
                for nm,(xt,at,ids) in zip(names,te):
                    si=None if nm=='T2' else int(nm[-1]); R4=xt.shape[1]; g={}
                    def zv(y,x):
                        if (y,x) not in g:
                            with amp(): g[y,x]=torch.cat([net.encode_visual(fe(V.warp_raw_bicubic(r[j:j+256],f(y),f(x)))) for j in range(0,N,256)]).float()
                        return g[y,x]
                    with amp(): zn=torch.stack([torch.cat([net.encode_neural(torch.tensor(xt[j:j+256,k]).to(dev),torch.tensor(at[j:j+256,k]).to(dev),si) for j in range(0,N,256)]).float() for k in range(R4)],1)
                    zm=F.normalize(zn.mean(1),dim=1); LL=lambda y,x:sc*zm@F.normalize(sum(zv(y+a,x+b) for a in(-1,0,1) for b in(-1,0,1)),dim=1).T
                    if si is None: G={(y,x):sink(LL(y,x)).exp().max(1).values.mean().item() for y in range(-R,R+1) for x in range(-R,R+1)}; y,x=max(G,key=G.get)
                    else: y,x=float(sh[si,0]),float(sh[si,1])
                    L=LL(y,x); mg=torch.zeros(N,N,device=dev)
                    for k in range(R4): mg+=T*torch.logsumexp(torch.stack([sc*zn[:,k]@zv(y+a,x+b).T/T-.15*(a*a+b*b) for a in range(-GZ,GZ+1) for b in range(-GZ,GZ+1)]),0)
                    for key,q in(('tta',L),('gaze',mg)): q=q-q.max(1,keepdim=True).values; acc[nm+'_'+key]=acc.get(nm+'_'+key,0)+q.cpu()
                    if ids is not None: acc[nm+'_ids']=ids
                    rep[nm]=dict(pos=(round(y,2),round(x,2)),conf=round(sink(mg).exp().max(1).values.mean().item(),4),**({'top1':round((mg.argmax(1)==ar).float().mean().item(),4),'nll':round(-torch.log_softmax(mg,1)[ar,ar].mean().item(),4)} if mode=='r3' else {}))
            n+=1; print('SUMMARY',json.dumps(dict(m=m,arm=arm,s=s,train=round(tt),total=round(time.time()-t),**rep)),flush=True)
            np.savez(out+f'/N_{mode}_{m}.npz',n=n,**{k:(v if k.endswith('ids') else (v/n).clamp(min=-60).half().numpy()) for k,v in acc.items()})
if __name__=='__main__':
    if sys.argv[1]=='worker': run2(int(sys.argv[2]),sys.argv[3],sys.argv[4])
    else:
        ng=torch.cuda.device_count(); assert ng,'no GPU'; ps=[subprocess.Popen([sys.executable,os.path.abspath(__file__),'worker',str(i),sys.argv[2],sys.argv[3]],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i%ng),PYTHONUNBUFFERED='1')) for i in range(2)]; rc=[p.wait() for p in ps]; print('rc',rc,flush=True); assert not any(rc)
