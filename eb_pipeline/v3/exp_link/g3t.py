"""Per-trial gaze (offset shared by the six views) and gain for Task 3. usage: g3.py MOUSE S(0..3) proxy|real
proxy = repeat 3 of session S held out, encoders/EB blind to it (exp_t3c p2.py recipe, M5 models). real = the 2748 test trials of that session (exp_t3c final.py recipe).
The offset effect on every view: response change of the CNN heads (w4+b5, session's own transform), mapped to the view's bins by a per-unit-bin ridge fitted on the encoder predictions."""
import sys,os,time; os.environ.setdefault('HEAD','b5'); m,s,mode=sys.argv[1],int(sys.argv[2]),sys.argv[3]
sys.path.insert(0,'/home/user/work/exp_t3c'); from t3c import *
import importlib.util as iu
torch.set_num_threads(int(os.environ.get('NT','2'))); GZ='/home/user/work/exp_gaze/'; t0=time.time(); U_=MICE[m]; mi=['mice1','mice2'].index(m)
grid=[(a,b) for a in range(-3,4) for b in range(-3,4) if a*a+b*b<=9.5]; blind=mode=='proxy'
# --- encoder response change per offset (subset of encoders, own transform of session s), kept in the 9 heads
fn=GZ+f'D9_{m}_{s}_{"r3" if blind else "all"}.npy'
if not os.path.exists(fn):
    sp=iu.spec_from_file_location('l2c','/home/user/work/exp_t2c/lib2c.py'); sys.path.insert(0,'/home/user/work/exp_t2c'); L2=iu.module_from_spec(sp); sp.loader.exec_module(L2)
    GP='/home/user/work/exp_gpu/dl/siclink-enc-'; fs=[GP+(f'blind/models/rep3_{c}_f-1_s0.pt' if blind else f'all/models/all_{c}_f-1_s0.pt') for c in ('a48','b64')]
    out=[]
    for h in ('w4','b5'):
        e=L2.EncSet(fs,False,head=h); sl=slice(sum(L2.UL[:mi]),sum(L2.UL[:mi+1])); acc=[]
        with torch.no_grad():
            f=lambda d:sum(e._ro(net,net.warp(F_,net.th[mi,s]+torch.tensor([d[0],d[1],0.])).flatten(2),sl,s) for net,_,F_ in e.items)/len(e.items)
            z0=f((0.,0.)); out.append(np.stack([(f((float(a),float(b)))-z0).numpy().astype(np.float16) for a,b in grid]).reshape(len(grid),2748,U_,-1))
    D9=np.concatenate(out,-1); np.save(fn,D9)
else: D9=np.load(fn)
print('offset effects',D9.shape,'%.0fs'%(time.time()-t0),flush=True)
ALL=[np.arange(4)]*4; K3=[np.array([0,1,2])]*4; keep=K3 if blind else ALL
if blind:
    def raw3(t):
        d=np.load(f'/home/user/work/exp_enc3/raw/{t}.npz'); return {mm:(d[f'{mm}_w4_in'],d[f'{mm}_b5_in']) for mm in MICE}
    cnn=cnn_mean([load_raw('r3',-1,0),load_raw('r3e60',-1,1),load_raw('r3',-1,2),raw3('rep3_a48_s0'),raw3('rep3_b64_s0')])[m]
else:
    d=np.load(C3+f'gcf_{m}.npz'); cnn=(d['w4_own'].astype(np.float32),d['b5_own'].astype(np.float32))
P9=np.concatenate([cnn[0][s].reshape(2748,U_,4),cnn[1][s].reshape(2748,U_,5)],-1)
SET=[(0,.5),(1,.5),(1,.35),(1,.2),(0,.35)]; VS=[[] for _ in SET]; base=0
def t1raw():
    d=np.load(f'/home/user/data/official/test/task1/{m}/session{s+1}.npz',allow_pickle=False); p=d['trial_ptr']; n=len(p)-1; tr=np.repeat(np.arange(n),np.diff(p)); X=np.zeros((n,U_,50),np.uint8); np.add.at(X,(tr,d['unit_index'],d['spike_samples']//150),1); return X
X1=t1raw()
for v in DEFVIEWS:
    Z,mu,sd=view_Z(m,v); kr=krr_cf(m,v,keep,'r3' if blind else 'all')
    if blind: x=Z[s][:,3].reshape(2748,-1); E=prior(m,v,keep,cnn,kr)
    else: dd=np.load(O+f't3_{m}_{s+1}.npz') if 'O' in globals() else np.load(f'/home/user/work/exp_t3/cache/t3_{m}_{s+1}.npz'); x=(vfeat(dd['X'],v)-mu[s])/sd[s]; E=prior(m,v,keep,None,kr,sep=[cnn])
    nb=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); tp=templates_h([Zd[k][:,keep[k]] for k in range(4)],s,E,nb,**HP)
    r1=((vfeat(X1,v)-mu[s])/sd[s]).reshape(340,20,-1); r1=T64(r1-r1.mean(1,keepdims=True)).reshape(6800,-1); S1=(r1.T@r1)/6460; d0=2748*(len(keep[s])-1); S0=tp['Ss']; print(v,'noise variance ratio Task 1 / train %.3f'%(torch.trace(S1)/torch.trace(S0)).item(),flush=True); Ws=[]
    for t1,sh in SET: S=(d0*S0+6460*S1)/(d0+6460) if t1 else S0; dS=torch.diag(torch.diag(S)); C=(1-sh)*S+sh*dS+tp['Vp']+.1*dS; w,Q=torch.linalg.eigh(C); Ws.append((Q/w.sqrt()).float())
    # map 9 heads -> view bins on the encoder's own predictions (targets: E of the view)
    A=np.concatenate([P9,np.ones((2748,U_,1),np.float32)],-1).transpose(1,0,2).astype(np.float64); Y=np.asarray(E[s]).reshape(2748,U_,nb).transpose(1,0,2).astype(np.float64)
    M=np.linalg.solve(A.transpose(0,2,1)@A+3*np.eye(10),A.transpose(0,2,1)@Y)[:,:9]
    for q_,W in enumerate(Ws): VS[q_].append((tp['T'].float()@W,torch.tensor(np.asarray(x),dtype=torch.float32)@W,M.astype(np.float32),W))
    import t3b as _T; _T._vz.clear()
print('views ready %.0fs'%(time.time()-t0),flush=True)
c=lambda L:L-L.max(1,keepdim=True)[0]; out={}
for (t1,sh),V in zip(SET,VS):
    ARMS={'none':(0,0,1.),'g1s':(1.,.2,.65)}
    acc={k:None for k in ARMS}
    for gi,(a,b) in enumerate(grid):
        s0=torch.zeros(2748,2748); s2=torch.zeros(2748,2748); D=D9[gi].astype(np.float32)
        for T,x,M,W in V:
            d=torch.tensor(np.einsum('nuh,uhb->nub',D,M).reshape(2748,-1)); d=d-d.mean(0); Tw=T+d@W; pn=(Tw**2).sum(1); yp=x@Tw.T; den=1+.04*pn
            s0+=(yp-.5*pn)/6; s2+=(yp-.5*pn+.02*(yp-pn)**2/den-.5*torch.log(den))/6
        for k,(sdg,sg,tg) in ARMS.items():
            if sdg==0:
                if not(a or b): acc[k]=(s2 if sg else s0).clone()
                continue
            q=(s2 if sg else s0)/tg-(a*a+b*b)/(2*sdg*sdg); acc[k]=q if acc[k] is None else torch.logaddexp(acc[k],q)
    for k in ARMS: out[f'{k}_t{t1}_s{sh}']=c(acc[k]*ARMS[k][2])
if blind:
    i=torch.arange(2748)
    h0=None
    for k,L in out.items():
        r=met(L); H=linear_sum_assignment(-sinkhorn_log(L/1.5).numpy())[1]==np.arange(2748); h=(L.argmax(1)==i).numpy().astype(float); h0=h if h0 is None else h0
        ln=f'{m} s{s+1} {k:6s} top1 {r["top1"]:.4f} ({(h-h0).mean():+.4f} +- {(h-h0).std()/2748**.5:.4f}) top20 {r["top20"]:.4f} nll {r["nll"]:.4f} (T {r["Tn"]}) psk {r["psk"]:.4f} one-to-one {H.mean():.4f}'; print(ln,flush=True); None
np.savez(f'/dev/shm/T1C_{m}_{s}_{mode}.npz',**{k:v.clamp(min=-200).numpy().astype(np.float16) for k,v in out.items()},**({} if blind else {'ids':dd['ids']})); print('done %.0fs'%(time.time()-t0),flush=True)
