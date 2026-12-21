# verifier (round 2): are the cross-fitted predictions built ONLY from models that did not train on the char?
#  independent forward code (exp_enc2/predict.py), raw official pictures. For each of the 40 cf models:
#   - .pt 'fold' field == name;  - predict its held-out fold chars + 120 random chars of trained folds; raw MSE to the 4-trial mean (b5) held-out vs trained
#  rebuild cnn2_cf = mean over the 8 models whose held-out fold contains the char -> compare with exp_gpu/pred and exp_t3c/gcf
import sys,time,numpy as np,torch
torch.set_num_threads(2)
sys.path.insert(0,'/home/user/work/exp_enc2')
from predict import load_models, predict_images
G='/home/user/work/exp_gpu/'; W='/home/user/work/'
img=(np.load('/home/user/data/official/train/pictures.npz')['images']>=128).astype(np.float32)
FOLDS=np.load(W+'exp_enc/pred_mice1.npz')['folds'].astype(int); MICE=['mice1','mice2']; FS=['b5','w4']
Zm={(m,h):np.load(W+f'exp_enc/zc/Z_{m}_{h}.npy').mean(2) for m in MICE for h in FS}
acc={(m,h):np.zeros(Zm[m,h].shape,np.float32) for m in MICE for h in FS}; cnt=np.zeros(2748,int); rng=np.random.default_rng(0); t0=time.time(); rat=[]
for c in ('a48','b64'):
    for f in range(5):
        for s in range(4):
            tag=f'cf_{c}_f{f}_s{s}'; fn=G+f'dl/siclink-enc-cf/models/{tag}.pt'; d=torch.load(fn,weights_only=False,map_location='cpu'); assert d['fold']==f and d['seed']==s
            te=np.flatnonzero(FOLDS==f); trn=rng.choice(np.flatnonzero(FOLDS!=f),120,replace=False); idx=np.concatenate([te,trn]); P=predict_images(load_models(fn),img[idx]); o=[]
            for m in MICE:
                for h in FS:
                    p=P[m,h][:4]; acc[m,h][:,te]+=p[:,:len(te)]/8
                    if h=='b5': o+=[float(((p[:,:len(te)]-Zm[m,h][:,te])**2).mean()),float(((p[:,len(te):]-Zm[m,h][:,trn])**2).mean())]
            cnt[te]+=1; rat.append((o[0]/o[1],o[2]/o[3]))
            print(tag,'b5 MSE to trial means held-out/trained chars: mice1 %.4f/%.4f (ratio %.2f) mice2 %.4f/%.4f (ratio %.2f) %.0fs'%(o[0],o[1],o[0]/o[1],o[2],o[3],o[2]/o[3],time.time()-t0),flush=True)
rat=np.array(rat); print('all 40 models: held-out/trained MSE ratio min %.3f max %.3f (mice1), min %.3f max %.3f (mice2); models per char: %s'%(rat[:,0].min(),rat[:,0].max(),rat[:,1].min(),rat[:,1].max(),np.unique(cnt)))
for m in MICE:
    P=np.load(G+f'pred_{m}.npz'); g=np.load(W+f'exp_t3c/gcf_{m}.npz'); assert (P['folds']==FOLDS).all() and (g['folds']==FOLDS).all()
    for h in FS:
        print(m,h,'rebuilt (held-out models only) vs exp_gpu/pred cnn2_cf: max|diff| %.4f rms %.5f (pred rms %.3f) ; vs exp_t3c/gcf: max|diff| %.4f'%(np.abs(acc[m,h]-P[h+'_cnn2_cf']).max(),np.sqrt(((acc[m,h]-P[h+'_cnn2_cf'])**2).mean()),np.sqrt((P[h+'_cnn2_cf']**2).mean()),np.abs(acc[m,h]-g[h+'_own'].astype(np.float32)).max()),flush=True)
