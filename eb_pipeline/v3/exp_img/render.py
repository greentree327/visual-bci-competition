"""Gated expected-OCF image rendering.

    from render import render
    imgs = render(score_matrix, T, glyphs, workers=2, cache='/path/ckpt.npz')   # uint8 [n,64,64]

score_matrix [n rows, m glyphs] log-score, T Sinkhorn temperature, glyphs [m,64,64] bool/uint8.
Per row: crisp glyph = decide.py 'mbr_hung' (Hungarian on posterior-expected utility). For rows whose max posterior
is below SKIP_ABOVE, an image is optimised to maximise the posterior-expected OCF over the row's top-K glyphs with a
registration-aware objective (the scorer's rigid + smooth alignment of each candidate glyph to the current image is
re-run every STEPS Adam steps), then sharpened (value**POWER). The optimised image replaces the crisp glyph only when
its near-official expected score over the top-K glyphs exceeds the crisp glyph's by more than MARGIN.
Cost: about 10-20 CPU-seconds per optimised row (1 thread); rows are independent, so use `workers` / several machines
(`rows=` restricts the call to a subset; `cache` makes it resumable).
Settings below were fixed on 780 held-out proxy rows (main.py -> main_*.jsonl, tables: an3.py); do not tune them on the leaderboard.
Measured with the official scorer: +2.2 / +1.6 (Task 3 mice1 / mice2), +0.5 / +2.3 (Task 2) OCF per cell over mbr_hung.
"""
import os, sys, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
for p in (HERE,'/home/user/work/exp_t3','/home/user/visual-bci-competition/baseline'):
    if p not in sys.path: sys.path.insert(0,p)
TOPK=32; ROUNDS=3; STEPS=10; LR=0.35; REG_ITERS=30; POWER=1.6; GATE_ITERS=40
MARGIN=2.0          # use the optimised image where E[opt]-E[crisp] > MARGIN (OCF points, top-K posterior)
SKIP_ABOVE=0.4      # rows with max posterior >= this keep the crisp glyph without optimising

_G=None
def _init(glyphs):
    global _G
    import torch; torch.set_num_threads(1); _G=glyphs
def _row(args):
    r,idx,w,crisp=args
    import torch, olib2 as o
    T=_G[idx]; init=(T*w[:,None,None]).sum(0); init=init/max(init.max(),1e-6)
    img=o.optimise(T,w,init,rounds=ROUNDS,steps=STEPS,lr=LR,reg_iters=REG_ITERS)
    out=o.finish(img,POWER); Tt=torch.tensor(T)
    eo=float((o.fscore((out/255.).astype(np.float32),Tt,GATE_ITERS)*w).sum())
    ec=float((o.fscore(_G[crisp],Tt,GATE_ITERS)*w).sum())
    return r,out,eo,ec

def render(score_matrix, T, glyphs, workers=2, cache=None, rows=None, margin=MARGIN, verbose=False, return_info=False):
    import torch
    from scipy.optimize import linear_sum_assignment
    from decide import sinkhorn_posterior, build_utility
    glyphs=(np.asarray(glyphs)>0); Gf=glyphs.astype(np.float32); n,m=score_matrix.shape
    P=sinkhorn_posterior(score_matrix,T=T).astype(np.float32); P/=P.sum(1,keepdims=True)
    U=build_utility(glyphs,cache='/home/user/work/exp_t3/U.npy' if m==2748 else None).astype(np.float32); np.fill_diagonal(U,100)
    EU=P@U.T; rr,cc=linear_sum_assignment(-EU.astype(np.float64)); crisp=np.full(n,-1); crisp[rr]=cc
    if (crisp<0).any(): crisp[crisp<0]=EU[crisp<0].argmax(1)                     # only when n>m
    images=(glyphs[crisp]*255).astype(np.uint8); maxp=P.max(1)
    todo=np.flatnonzero(maxp<SKIP_ABOVE) if rows is None else np.asarray([r for r in rows if maxp[r]<SKIP_ABOVE],dtype=int)
    opt=np.zeros((n,64,64),np.uint8); Eo=np.full(n,np.nan); Ec=np.full(n,np.nan)
    if cache and os.path.exists(cache):
        d=np.load(cache)
        if d['Eo'].shape[0]==n and np.array_equal(d['crisp'],crisp): opt,Eo,Ec=d['opt'],d['Eo'],d['Ec']
    todo=[r for r in todo if np.isnan(Eo[r])]
    def jobs():
        for r in todo:
            idx=np.argsort(-P[r])[:TOPK]; w=P[r,idx].astype(np.float64); yield int(r),idx,w/w.sum(),int(crisp[r])
    def save():
        if cache: np.savez_compressed(cache+'.tmp.npz',opt=opt,Eo=Eo,Ec=Ec,crisp=crisp); os.replace(cache+'.tmp.npz',cache)
    def take(k,res):
        r,im,eo,ec=res; opt[r]=im; Eo[r]=eo; Ec[r]=ec
        if verbose and k%50==0: print(f'render {k}/{len(todo)}',flush=True)
        if k%200==199: save()
    if len(todo):
        if workers<=1:
            _init(Gf)
            for k,j in enumerate(jobs()): take(k,_row(j))
        else:
            import multiprocessing as mp
            with mp.get_context('spawn').Pool(workers,initializer=_init,initargs=(Gf,)) as pool:
                for k,res in enumerate(pool.imap_unordered(_row,jobs(),chunksize=4)): take(k,res)
        save()
    use=(Eo-Ec>margin)&~np.isnan(Eo)
    if rows is not None: m_=np.zeros(n,bool); m_[np.asarray(rows,dtype=int)]=True; use&=m_
    images[use]=opt[use]
    if return_info: return images,dict(crisp=crisp,use=use,Eo=Eo,Ec=Ec,maxp=maxp)
    return images
