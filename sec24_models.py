"""Section 24: honest reconstruction from mouse 1, session 1. Run from project root."""
import os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'Kaggle data/siclink_chinese_character_decoding_dataset/train'
OUT=ROOT/'sec24_runs'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'baseline'))
from src.ocf.score import score
torch.set_num_threads(2)

def split(seed=42):
    perm=np.random.default_rng(seed).permutation(2748)
    return perm[275:],perm[:275]

def images():
    with np.load(DATA/'pictures.npz') as f:
        return f['images'].reshape(-1,64,64)

def record(session):
    # Average all four presentations within a single recording block.
    with np.load(DATA/'mice1'/f'session{session}.npz') as f:
        y=f['target']
        assert np.all(np.bincount(y)==4)
        assert np.all(np.diff(f['group_ptr'])==1)
        labels=np.repeat(y,np.diff(f['trial_ptr']))
        idx=(labels*134+f['unit_index'])*25 + f['spike_samples']//300
        hist=np.bincount(idx,minlength=2748*134*25).reshape(2748,134,25).astype('f')/4
    # 10 ms counts smoothed across bins, 50 ms counts, and a total response.
    from scipy.ndimage import gaussian_filter1d
    smooth=gaussian_filter1d(hist,1.45,axis=-1)[:,:,2::2]
    coarse=hist.reshape(2748,134,5,5).sum(-1)
    total=hist.sum(-1,keepdims=True)
    return np.sqrt(np.concatenate([smooth,coarse,total],axis=-1)+.015).reshape(2748,-1)

def prepare():
    for j in range(1,5):
        path=OUT/f'neural{j}.npy'
        if not path.exists():
            np.save(path,record(j))
        print('Prepared',path.name,flush=True)

from sec24_contour import contour_features

def norm(x):
    return F.normalize(x,dim=-1)

def inputs(seed,device):
    train,valid=split(seed)
    arrays=[]
    for j in range(1,5):
        a=np.load(OUT/f'neural{j}.npy')
        mean=a[train].mean(0)
        std=a[train].std(0).clip(.06)
        arrays.append((a-mean)/std)
    features=torch.from_numpy(np.stack(arrays)).to(device)
    y=torch.from_numpy(images()[train].astype('f')/255).to(device)[:,None]
    contour=torch.cat([contour_features(t) for t in y.split(48)])
    pix=norm(y.flatten(1))
    vis=torch.cat([norm(F.avg_pool2d(y,s).flatten(1)) for s in (2,4,8)]+[contour],dim=1)
    return features[:,train],features[0,valid],y,norm(vis-vis.mean(0)),pix,contour

class Pair(nn.Module):
    def __init__(self,p,d):
        super().__init__()
        self.gain=nn.Parameter(torch.ones(4,p))
        self.neural=nn.Sequential(nn.Dropout(.28),nn.Linear(p,384),nn.LayerNorm(384),
                                  nn.GELU(),nn.Dropout(.2),nn.Linear(384,128))
        self.visual=nn.Sequential(nn.Linear(d,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,128))
    def brain(self,x,j):
        return norm(self.neural(x*self.gain[j]))

def train_pair(data,objective,seed=24,epochs=30):
    x,q,y,v,pix,contour=data
    device=x.device
    torch.manual_seed(seed)
    model=Pair(x.shape[-1],v.shape[-1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.03)
    source=contour if objective=='contour' else pix
    sim=source@source.T
    # Balance sharpness across similarity scales before softmax.
    sim.fill_diagonal_(float('nan'))
    temp=(sim.nan_to_num().std()*.5).clamp_min(.01)
    sim.fill_diagonal_(-torch.inf)
    alpha=0 if objective=='hard' else .3
    scores=[]
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(y),device=device).split(192):
            # Distinct IDs per batch. Select one of the four sessions per ID.
            j=torch.randint(4,(len(ids),),device=device)
            u=model.brain(x[j,ids],j)
            w=norm(model.visual(v[ids]))
            logits=u@w.T/.08
            target=(1-alpha)*torch.eye(len(ids),device=device)+alpha*(sim[ids][:,ids]/temp).softmax(1)
            loss=-(target*(logits.log_softmax(1)+logits.T.log_softmax(1))).sum(1).mean()/2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in [epochs//2-1,epochs*3//4-1,epochs-1]:
            model.eval()
            with torch.no_grad():
                scores.append((model.brain(q,0)@norm(model.visual(v)).T).cpu())
    return torch.stack(scores).mean(0).numpy()

def fit_pairs(seed=42,device='cpu',epochs=30):
    data=inputs(seed,device)
    train,valid=split(seed)
    for objective in ('contour','hard','pixel'):
        t=time.time()
        logits=train_pair(data,objective,epochs=epochs)
        assert np.isfinite(logits).all()
        np.savez(OUT/f'{seed}_{objective}.npz',logits=logits,train=train,valid=valid)
        print(objective,'finished in',round(time.time()-t,1),'s',flush=True)

