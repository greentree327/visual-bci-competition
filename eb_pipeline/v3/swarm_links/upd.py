"""Leave-one-recording-out link nets for one mouse. usage: upd.py HELD(mice1|mice2|real) MOUSE CAVPREFIX NETPREFIX NEWPREFIX
Pairs come from bp5 -cav orders (order without that recording). Nets: {NETPREFIX}_{mouse}_{X}.pt fitted without X (and never on the held mouse's session 4); X=5 uses every allowed session.
Writes new 5N x 5N link files {NEWPREFIX}_{mouse}_{s}.npy (known-trial block replaced, Task-3 rows kept) and, for the held mouse, session 4 (4N x 4N)."""
import sys; exec(open('/home/user/work/swarm/i/bl.py').read().split("\nif __name__")[0]); HELD,mm,CAV,NP_,NEW=sys.argv[1:6]; CFG=[20,20,40,1,2,8]; REC=[(HELD,1),(HELD,2),(HELD,3)] if HELD!='real' else [('mice1',s) for s in(1,2,3,4)]; ot='mice1' if HELD=='mice2' else 'mice2'; REC=REC+[(ot,s) for s in(1,2,3,4)]
def lpath(m,s):
    if m!=HELD: return f'/dev/shm/b_full_{m}_{s}.npy'
    f=f'/dev/shm/i_full{m}_{m}_{s}.npy'; return f if os.path.exists(f) else f'/dev/shm/b_full{m}_{m}_{s}.npy'
links=lambda m,s: np.load(lpath(m,s),mmap_mode='r')
def order(f,shuf=None,cap=.98):
    m,s=f[4:-4].split('_'); x=np.fromfile(CAV+str(REC.index((m,int(s)))),np.dtype([('r','i4'),('a','i4'),('b','i4'),('p','f4')])); k=(x['p']>.005)&(x['a']!=x['b']); x=x[k]; return x['r'].astype(int),x['a'].astype(int),x['b'].astype(int),np.minimum(x['p'],cap)
def apply(net,xt,yt,oldf,out,full=True):
    n=4*N; D=np.load(oldf,mmap_mode='r'); a=net.a.item(); r=torch.zeros(n); k=torch.zeros(n); BLK=687
    with torch.no_grad():
        L,R_,r0,k0=net.uv(xt,yt); Rt=R_.T.contiguous()
        def rows(i): z=torch.tensor(np.asarray(D[i:i+BLK,:n]).astype(np.float32)/10); bad=z<=-12; z=a*z+L[i:i+BLK]@Rt+r0[i:i+BLK,None]+k0; z[bad]=-40; return z
        for it in range(3):
            ks=torch.full((n,),-1e9)
            for i in range(0,n,BLK): ks=torch.logaddexp(ks,torch.logsumexp(rows(i)+r[i:i+BLK,None],0))
            k=-(ks-np.log(n))
            for i in range(0,n,BLK): r[i:i+BLK]=-(torch.logsumexp(rows(i)+k,1)-np.log(n))
        O=np.lib.format.open_memmap(out+'.part','w+',np.int8,(5*N,5*N) if full else (n,n))
        for i in range(0,n,BLK): O[i:i+BLK,:n]=((rows(i)+r[i:i+BLK,None]+k).clamp(max=12)*10).round().clamp(-127,127).to(torch.int8).numpy(); 
        if full:
            for i in range(0,n,BLK): O[i:i+BLK,n:]=D[i:i+BLK,n:]
            O[n:]=D[n:]
        O.flush(); del O; os.rename(out+'.part',out)
def build(d): n=BL(d['U'],d['Px'],d['Py']); n.load_state_dict(d['net']); return n
if __name__=='__main__':
    SL=[s for m,s in REC if m==mm]; SS={s:load_s(mm,s) for s in SL}
    for X in SL+[5]:
        f=f'{NP_}_{mm}_{X}.pt'; tr=[s for s in SL if s!=X]; te=[SS[X]] if X in SS else []
        if os.path.exists(f): net=build(torch.load(f))
        else: net,o=train(mm,[SS[s] for s in tr],te,CFG); torch.save(dict(U=UN[mm],Px=net.Px,Py=net.Py,net=net.state_dict(),train=tr),f); P(mm,'net for',X,'trained on',tr,*(['present %.3f gain %+.4f'%(ev(None,*SS[X]),o[-1][0]-ev(None,*SS[X]))] if te else []))
        out=f'{NEW}_{mm}_{X}.npy'
        if X in SS and not os.path.exists(out): apply(net,SS[X][0].xt,SS[X][0].yt,lpath(mm,X),out)
        if X==5 and mm==HELD and not os.path.exists(f'{NEW}_{mm}_4.npy'): x,y=fx(mm,4); apply(net,torch.tensor(x),torch.tensor(y),lpath(mm,4),f'{NEW}_{mm}_4.npy',False)
    P('done',mm)
