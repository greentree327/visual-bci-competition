# frozen MICrONS visual-cortex core (cajal/fnn, MIT) on the training glyphs. usage: feat.py SIZE(px of the glyph on the 144x256 monitor) INV(0|1) [NMAX]
import sys,time,csv,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/home/user/cajal/fnn'); from importlib.util import spec_from_file_location,module_from_spec
from types import ModuleType
pk=ModuleType('fnn.microns'); pk.__path__=['/home/user/cajal/fnn/fnn/microns']; sys.modules['fnn.microns']=pk      # skips the package's downloader
from fnn.microns.build import network
torch.set_num_threads(2); torch.set_grad_enabled(False); W='/home/user/ext/fnn_w/p/'; SZ,INV=int(sys.argv[1]),int(sys.argv[2]); NM=int(sys.argv[3]) if len(sys.argv)>3 else 2748
u=[int(r['units']) for r in csv.DictReader(open(W+'scans.csv')) if (r['session'],r['scan_idx'])==('8','5')][0]; net=network(u); sd={**torch.load(W+'params_core.pt',map_location='cpu',weights_only=True),**torch.load(W+'params_8_5.pt',map_location='cpu',weights_only=True)}
print(net.load_state_dict(sd,strict=True)); net.eval(); G=torch.tensor(np.load('/home/user/data/official/train/pictures.npz')['images'].astype(np.float32)/255)[:NM,None]; G=1-G if INV else G
bg=float(G[:,:,0,0].median()); g=F.interpolate(G,size=(SZ,SZ),mode='area' if SZ<=64 else 'bilinear'); mon=torch.full((len(G),1,144,256),bg); y,x=(144-SZ)//2,(256-SZ)//2; mon[:,:,y:y+SZ,x:x+SZ]=g; P=lambda m:(net.reset(),net.perspective(stimulus=m,perspective=torch.zeros(len(m),2),pad_mode='replicate'))[1]      # reset: the monitor caches its batch size
pr=P(mon[:8]); b=P(torch.full((1,1,144,256),bg)); d=(pr-b).abs().sum((0,1)); r=d.sum(1).nonzero().flatten(); c=d.sum(0).nonzero().flatten(); print('retina',tuple(pr.shape),'glyph rows',int(r[0]),int(r[-1]),'cols',int(c[0]),int(c[-1]),'bg',bg,flush=True)
H=(int(r[0])+int(r[-1])+1)//2; C=(int(c[0])+int(c[-1])+1)//2; h=48; y0=min(max(H-h,0),128-2*h); x0=min(max(C-h,0),192-2*h); crop=lambda t:t[:,:,y0:y0+2*h,x0:x0+2*h]; out=[]; t0=time.time(); BS=32
for i in range(0,len(G),BS):
    m=crop(P(mon[i:i+BS])).repeat(1,4,1,1); n=len(m); z=crop(b).repeat(n,4,1,1); net.reset(); fr=[]
    for t in range(11):
        md=net.modulation(modulation=torch.zeros(n,8),stream=None); f=net.core(perspective=z if t<4 else m,modulation=md,stream=None)
        if t==3: f0=f
        if t in(5,6,7,8,9,10): fr.append(f)
    out.append(torch.stack([sum(fr[:3])/3-f0,sum(fr[3:])/3-f0],1).half())
    if i in(0,BS*4): print(i,tuple(f.shape),'%.1fs'%(time.time()-t0),flush=True)
np.save(f'F_{SZ}_{INV}.npy' if NM==2748 else 'F_test.npy',torch.cat(out).numpy()); print('done %.0fs'%(time.time()-t0))
