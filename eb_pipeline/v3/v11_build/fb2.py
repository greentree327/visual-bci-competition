# fallback images from what is already on disk. Output: r_fb_t2.npz, r_fb_t3.npz in the format of make_submission.py (opt, Eo, Ec, crisp)
import re; src=open('fb1.py').read(); exec(src.split("; out=[]; t=time.time()")[0]); t=time.time(); g=torch.tensor(G)
def ovl(old,J,k): m=dict(zip(old['idx'][k].astype(int).tolist(),(np.exp(-old['q8'][k].astype(np.float32)/255*13.9) if 'q8' in old else old['w'][k].astype(np.float32)).tolist())); so=sum(m.values()); w=J['w'][k]/J['w'][k].sum(); return sum(min(m.get(int(x),0)/so,float(y)) for x,y in zip(J['idx'][k],w))
for task,f,fo in(('t3','jobs9_t3.npz','../v9/jobs9_t3.npz'),('t2','jobs9_t2.npz','../v9/jobs_t2_v9.npz')):
    J=R.load_jobs(f); old=dict(np.load(fo)); n=len(J['sid']); opt=np.zeros((n,64,64),np.uint8); Eo=np.full(n,np.nan); Ec=np.full(n,np.nan); cand=[]
    for k in range(n):
        if J['maxp'][k]>=.4: continue
        s=str(J['sid'][k])
        if task=='t2': z=r9i[s]; u=ro['Eo'][z]-ro['Ec'][z]>1; x=ro['opt'][z] if u else None
        else: x=np.rint(dec(s)*255).astype(np.uint8); u=((x>0)&(x<255)).any()
        if not u: continue
        o=ovl(old,J,k)
        if task=='t3':
            if o>.6: opt[k]=x; Eo[k]=2; Ec[k]=0
        elif o>.2: opt[k]=x; cand.append(k)
    if task=='t2':
        print('exact scoring of',len(cand),'rows',flush=True)
        for q in np.array_split(np.array(cand),max(len(cand)//8,1)):
            w=J['w'][q][:,:32]; w=w/w.sum(1,keepdims=True); T=g[torch.tensor(J['idx'][q][:,:32].astype(int))]; Eo[q]=(R.fscore_b(torch.tensor(opt[q].astype(np.float32)/255),T,40)*w).sum(1)+1; Ec[q]=(R.fscore_b(g[torch.tensor(J['crisp'][q].astype(int))],T,40)*w).sum(1)   # +1 cancels the margin
    print(task,'old grey images kept',int((Eo-Ec>1).sum()),'of',n,f'{time.time()-t:.0f}s',flush=True); np.savez_compressed(f'r_fb_{task}.npz',sid=J['sid'],opt=opt,Eo=Eo,Ec=Ec,crisp=J['crisp'])
