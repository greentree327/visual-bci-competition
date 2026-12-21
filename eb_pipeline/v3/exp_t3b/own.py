# own Gabor-KRR predictors at several ridge penalties (exp_enc krr recipe = RP.enc_two_stage, computed in the kernel eigenbasis so that
# extra penalties are nearly free), cross-fitted over chars (cv_cache folds), fitted only on the repeats in keep
# (so they can exclude a held-out repeat -> honest 2748-way proxies).
from lib import *
sys.path.insert(0,'/home/user/visual-bci-competition/eb_pipeline')
import run_pipeline as RP
torch.set_num_threads(1)   # run_pipeline sets 4 threads at import: catastrophic on the shared box
LAMS=((1500,15000),(5000,50000),(15000,150000),(50000,500000))
_cv={}
def get_cv():
    if 'cv' not in _cv:
        _cv.update(torch.load('/home/user/work/exp_t3/cv_cache.pt',weights_only=False)); _cv['KteV']=[kr.Kte@kr.V for kr in _cv['cv'].kr]
    return _cv['cv']
def own_krr(Zv,keep,lams=LAMS,tag=None):
    """Zv (4,N,R,D); keep[k] repeat indices. -> (4,N,D,len(lams)) float32"""
    fn=f'/home/user/work/exp_t3b/own_{tag}.npy' if tag else None
    if fn and os.path.exists(fn): return np.load(fn)
    cv=get_cv(); ys=[T64(Zv[k][:,keep[k]].mean(1)) for k in range(4)]; ntot=sum(len(k) for k in keep)
    pooled=T64(sum(Zv[k][:,keep[k]].sum(1) for k in range(4))/ntot); D=pooled.shape[1]
    out=np.zeros((4,2748,D,len(lams)),np.float32)
    for f,kr in enumerate(cv.kr):
        tr=torch.as_tensor(cv.folds!=f); KV=_cv['KteV'][f]; ev=kr.ev[:,None]
        mp=pooled[tr].mean(0); Qp=kr.V.T@(pooled[tr]-mp); ms=[y[tr].mean(0) for y in ys]; Qs=[kr.V.T@(y[tr]-m_) for y,m_ in zip(ys,ms)]
        for i,(l0,l1) in enumerate(lams):
            G=(ev/(ev+l0))*Qp; pte=KV@(Qp/(ev+l0))                      # p_tr - mean in eigen coords ; p_te - mean
            for k in range(4):
                a=(G*Qs[k]).sum(0)/(G**2).sum(0); R=Qs[k]-a*G
                out[k][~tr.numpy(),:,i]=(ms[k]+a*pte+KV@(R/(ev+l1))).numpy()
    if fn: np.save(fn,out)
    return out
if __name__=='__main__':   # check against RP.enc_two_stage
    Z=getZ('mice2','b5'); ALL=[np.arange(4)]*4; t=time.time(); K=own_krr(Z,ALL,lams=((15000,150000),)); print('fast',time.time()-t)
    ref=np.load(ENC+'krr_mice2_b5.npz')['cf'] if False else None
    cv=get_cv(); f=0; tr=cv.folds!=f; o=RP.enc_two_stage(cv.kr[f],Z[:,tr].mean((0,2)),[Z[k,tr].mean(1) for k in range(4)],lam=(15000,150000))
    print('max abs diff vs enc_two_stage',np.abs(o[2][1]-K[2][~tr,:,0]).max(), 'scale',np.abs(o[2][1]).mean())
