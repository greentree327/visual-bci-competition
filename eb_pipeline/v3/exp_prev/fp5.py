"""Early-window (0-40 ms) fingerprint for the real Task-2 session 5: directions, templates from the 4 training days (scores saved), and a check with the v8 assignment on confident rows. Needs no test labels."""
exec(open('/home/user/work/exp_prev/fp2.py').read().split("for k in(3,6,12,25)")[0])
d=np.load(f'/home/user/work/cache/t2_{m}_5.npz'); print({q:d[q].shape for q in d.files}); x=np.asarray(d['X']); y=sq(x,0,8).astype(np.float64); y=y.reshape(-1,4,U) if y.ndim==2 else y; y=(y-y.mean((0,1),keepdims=True))@L
out={'ids':d['ids']}; v8=np.load(f'/home/user/work/v8/t2_{m}.npz'); ids=[f'test_task2_pic{int(i)}' for i in d['ids']]; assert ids==[str(s) for s in v8['sample_ids']]
a=v8['assign']; mp=v8['maxp']; rng=np.random.default_rng(0)
for k in(3,6):
    E=lr(y.mean(1),e.mean((0,2)),*sig([0,1,2,3],k)); out[f'T2_{k}']=E.astype(np.float16)
    for lo,hi in((.9,1.1),(.5,.9),(0,.5)):
        r=np.flatnonzero((mp>=lo)&(mp<hi)); v=E[r,a[r]]-np.log(np.exp(E[r].astype(np.float64)).mean(1)); p=a[r][rng.permutation(len(r))]; u=E[r,p]-np.log(np.exp(E[r].astype(np.float64)).mean(1)); print(m,'k',k,'v8 confidence %.1f-%.1f rows %d: fingerprint info at the v8 character %.3f +- %.3f nats, scrambled %.3f'%(lo,hi,len(r),v.mean(),v.std()/len(r)**.5,u.mean()),flush=True)
np.savez(f'fp5_{m}.npz',**out)
