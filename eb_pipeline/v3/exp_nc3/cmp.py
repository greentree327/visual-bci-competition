# network variants against the v10 recipe at equal seeds, alone and inside the Task-2 blend (held-out session 4). usage: cmp.py MOUSE
import sys,os; m=sys.argv[1]; sys.argv=['c2n.py',m]
src=open('/home/user/work/exp_gaze/c2n.py').read(); exec(src.split("\nA={")[0]); ar=torch.arange(2748)
ld=lambda f,k:torch.tensor(np.load(f,allow_pickle=False)[k].astype(np.float32)); av=lambda fs_,k:c0(sum(ld(f,k) for f in fs_)/len(fs_)); D3='/home/user/work/exp_nc3/dl/'
base=[f'/home/user/work/exp_nc/dl/NC_{m}_anscombe_{s}.npz' for s in(0,1)]; b=None
def rep(lab,ms):
    global b
    C,w=cf(ms); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; o=U[a,I]; b=o if b is None else b; print(m,f'{lab:26s} nll {nll(C):.4f} OCF {o.mean():.2f} ({(o-b).mean():+.2f} +- {(o-b).std()/2748**.5:.2f}) w',[round(x,2) for x in w.tolist()],flush=True)
def al(lab,q): C,w=cf([q]); print(m,f'  alone {lab:18s} nll {nll(C):.4f} top1 {(C.argmax(1)==ar).float().mean():.4f}',flush=True)
rep('v9 blend (6 nets)',[g,H,N2]); B2=av(base,'gaze'); rep('blend, base x2',[g,H,B2]); al('base x2',B2); al('base x6',N2); best=[]
for arm in('avg','xday','tmpl','bs','all'):
    f=[D3+f'NC_{m}_{arm}_{s}.npz' for s in(0,1)]
    if not all(map(os.path.exists,f)): print('missing',arm); continue
    for k in('gaze','mem','m4'): al(arm+' '+k,av(f,k))
    q=av(f,'gaze'); rep(f'blend, {arm} x2',[g,H,q]); rep(f'v9 + {arm} x2',[g,H,N2,q]); rep(f'v9 + {arm} mem x2',[g,H,N2,av(f,'mem')])
