"""CPU forward model. No held-out labels enter training or synthesis.
Run python -B sec24_features.py from project root. Outputs are ordered by id arrays.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT/"Kaggle data"/"siclink_chinese_character_decoding_dataset"/"train"

def response(session, windows):
    with np.load(TRAIN/"mice1"/f"session{session}.npz") as b:
        target=b["target"]
        assert np.all(np.bincount(target)==4) and np.all(np.diff(b["group_ptr"])==1)
        trial=np.repeat(np.arange(len(target), dtype=np.int32),np.diff(b["trial_ptr"]))
        time=np.searchsorted(np.array(windows[1:])*30,b["spike_samples"],side="right")
        d=len(windows)-1
        counts=np.bincount((trial*134+b["unit_index"])*d+time,minlength=len(target)*134*d)
        grouped=counts.reshape(len(target),134*d)[target.argsort(kind="stable").reshape(-1,4)]
        return np.sqrt(grouped.astype("f")+.375)

def stats(train_ids,valid_ids,windows):
    means=[]
    for session in range(1,5):
        raw=response(session,windows)
        train=raw[train_ids]
        train_mean=train.mean((0,1),dtype="d").astype("f")
        train_std=np.maximum(train.std((0,1),dtype="d").astype("f"),.18)
        train=(train-train_mean)/train_std
        means.append(train.mean(1))
        if session==1:
            query=((raw[valid_ids]-train_mean)/train_std).mean(1)
            noise=(train-means[0][:,None]).reshape(len(train)*4,-1)
            cov=(noise.T@noise)/(len(train)*3)
    # Weight reference session twice to balance adaptation and denoising.
    signal=.4*means[0]+.2*sum(means[1:])
    return query,means[0],signal,cov

def pool(images,s):
    return images.reshape(len(images),64//s,s,64//s,s).mean((2,4))

def visual_kernel(images,n):
    # Valid images are last, included ONLY to compute optional oracle retrieval.
    K=0.
    for s,weight in [(2,.2),(4,.5),(8,.3)]:
        p=pool(images,s)
        h=np.diff(p,axis=1,append=p[:,-1:])
        v=np.diff(p,axis=2,append=p[:,:,-1:])
        for vals,w in [(p,.6),(np.abs(v),.2),(np.abs(h),.2)]:
            x=vals.reshape(len(p),-1)
            x=x-x[:n].mean(0)
            x=x/np.linalg.norm(x[:n],axis=1).mean()
            K+=weight*w*(x@x[:n].T)
    return K

def inverse(A):
    return cho_solve(cho_factor(A),np.eye(A.shape[0],dtype="f"))

def mapping(K,lam):
    n=K.shape[1]
    inv=inverse(K[:n]+np.eye(n,dtype="f")*lam)
    # Each training glyph's forward estimate leaves out its own response.
    loo=-inv/inv.diagonal()[:,None]
    np.fill_diagonal(loo,0.)
    return np.vstack((loo,K[n:]@inv))

def scores(query,templates,cov,shrink):
    precision=inverse((1-shrink)*cov+shrink*np.eye(len(cov),dtype="f"))
    # Four-repeat Gaussian log likelihood up to a query-specific constant.
    T=templates@precision
    return 4*((query@T.T)-.5*(templates*T).sum(1))

def diagnostic(name,S,n):
    oracle=S[:,n:]
    ranks=1+(oracle>oracle.diagonal()[:,None]).sum(1)
    print(name,"oracle hits @1 @5 and mean rank",int((ranks==1).sum()),int((ranks<=5).sum()),round(float(ranks.mean()),2),flush=True)

def run(valid_ids=None):
    with np.load(TRAIN/"pictures.npz") as a:
        images=a["images"].reshape(-1,64,64).astype("f")/255
    valid_ids=np.random.default_rng(42).permutation(len(images))[:275] if valid_ids is None else np.asarray(valid_ids)
    train_ids=np.setdiff1d(np.arange(len(images)),valid_ids)
    n=len(train_ids)
    print("training",n,"valid",len(valid_ids),"first ids",valid_ids[:6],flush=True)
    K=visual_kernel(images[np.r_[train_ids,valid_ids]],n)
    M=mapping(K,.45)
    K2=.75*K+.25*K*K
    M2=mapping(K2,.3)
    print("Fitted visual kernel",flush=True)
    out={}
    diagnostic_scores=[]
    for name,edges in [('coarse',[0,50,100,150,200,250]),('adaptive',[0,45,65,85,105,125,145,165,185,210,250])]:
        q,ref,signal,cov=stats(train_ids,valid_ids,edges)
        print("Loaded",name,flush=True)
        for suffix,Y,mapper,shrink in [('single',ref,M,1.),('pooled',signal,M,1.),('white',signal,M,.2),('nonlinear',signal,M2,.2)]:
            tag=name+"_"+suffix
            S=scores(q,mapper@Y,cov,shrink)
            diagnostic(tag,S,n)
            out[tag]=S[:,:n].copy()
            if suffix in ('nonlinear','white'):
                diagnostic_scores.append(S)
    S=np.mean(diagnostic_scores,axis=0)
    diagnostic('average',S,n)
    out['scores']=S[:,:n].copy()
    # Only training pictures and training-gallery scores used here.
    train_visual=images[train_ids].reshape(n,-1)
    for temp in (.5,1.,2.):
        weights=softmax(out['scores']/temp,axis=1)
        pred=(weights@train_visual).reshape(-1,64,64)
        out[f'pred_{temp:g}']=pred
        print('temperature',temp,'held-out pixel MSE',float(((pred-images[valid_ids])**2).mean()),flush=True)
    assert all(np.isfinite(arr).all() for arr in out.values())
    np.savez(ROOT/'sec24_features.npz',train_ids=train_ids,valid_ids=valid_ids,**out)
    return out

if __name__=="__main__":
    with threadpool_limits(2):
        run()

def project():
    # Inverse of a Gaussian encoding model. Condition on the signal covariance
    # plus the noise covariance of a 4-trial query. Reconstruct continuous pixels.
    with threadpool_limits(limits=2):
        with np.load(ROOT/'sec24_features.npz') as out:
            train_ids,valid_ids=out['train_ids'],out['valid_ids']
            S=out['scores']
            W=out['coarse_white']
        with np.load(TRAIN/"pictures.npz") as a:
            images=a["images"].reshape(-1,4096).astype("f")/255
        train=images[train_ids]
        baseline=train.mean(0)
        ys=train-baseline
        target=images[valid_ids]
        output={}
        def submit(key,est):
            pred=np.clip(est,0,1)
            output[key]=pred.reshape(-1,64,64)
            print(key,'pixel MSE',float(((pred-target)**2).mean()),flush=True)
        print("MSE baseline",float(((baseline-target)**2).mean()),flush=True)
        calibrated=.4*S+.6*W
        calibrated=(calibrated-calibrated.mean(1,keepdims=True))/calibrated.std(1,keepdims=True)
        for scale in (1.0,2.0):
            submit(f'tempered_{scale:g}',softmax(calibrated*scale,axis=1)@train)
        q,ref,signal,cov=stats(train_ids,valid_ids,[0,50,100,150,200,250])
        n=len(train)
        G=signal.T@signal/n
        for weight in (0.25,0.5):
            H=q@inverse(G + weight*(.8*cov+.2*np.eye(len(cov),dtype='f')))@signal.T/n
            submit(f'linear_{weight:g}',baseline+H@ys)
        # Candidate similarities are a weak proxy for a neural kernel.
        # Recover the estimated spatial coefficients by projecting them onto the
        # regularized, centered training-pixel basis.
        K=ys@ys.T/ys.shape[1]
        Hdual=calibrated@inverse(K+np.eye(n,dtype="f")*.2)
        latent=Hdual@ys
        submit('dual',baseline+.065*latent/latent.std(1,keepdims=True))
        np.savez(ROOT/'sec24_features_projection.npz',train_ids=train_ids,valid_ids=valid_ids,**output)
