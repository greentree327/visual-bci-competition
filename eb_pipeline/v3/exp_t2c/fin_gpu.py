"""T2D deliverable: mean of per-view (and optionally per-position) real LLs -> Sinkhorn -> decisions -> t2gpu_{MOUSE}.npz
usage: fin_gpu.py MOUSE T DECISION file1 file2 ...   (realLL npz with LL, LL0, ids, delta, models; DECISION = argmax|mbr|mbr_hung|hung)"""
from lib2c import *
sys.path.insert(0, "/home/user/work/exp_t3")
from decide import decide, sinkhorn_posterior
m, T, dec = sys.argv[1], float(sys.argv[2]), sys.argv[3]; fs = sys.argv[4:]; gl = np.load("/home/user/data/official/train/pictures.npz")["images"] >= 128
zs_ = [np.load(D_ + f) for f in fs]; ids = zs_[0]["ids"]; assert all((z["ids"] == ids).all() for z in zs_) and (ids == np.load(O + f"t2_{m}_5.npz")["ids"]).all()
LL = np.mean([z["LL"].astype(np.float64) for z in zs_], 0); LL0 = np.mean([z["LL0"].astype(np.float64) for z in zs_], 0); assert np.isfinite(LL).all()
P = sinkhorn_posterior(LL, T, iters=80); A = dict(assign_sinkhorn_argmax=P.argmax(1))
for k in ("mbr", "mbr_hung"): A["assign_" + k] = decide(LL, gl, mode=k, T=T)["assign"]
A["assign_hungarian"] = decide(LL, gl, mode="hung")["assign"]
a = A[{"argmax": "assign_sinkhorn_argmax", "mbr": "assign_mbr", "mbr_hung": "assign_mbr_hung", "hung": "assign_hungarian"}[dec]]
np.savez_compressed(D_ + f"t2gpu_{m}.npz", LL=LL.astype(np.float32), LL_init=LL0.astype(np.float32), ids=ids, sample_ids=np.array([f"test_task2_pic{i}" for i in ids]), assign=a, **A,
                    maxP=P.max(1).astype(np.float32), temperature=T, decision=dec, deltas=np.stack([z["delta"] for z in zs_]), delta=zs_[0]["delta"], models=zs_[0]["models"], view_files=np.array(fs))
log(f"[fin_gpu {m}] files {fs} | deltas {np.round(np.stack([z['delta'] for z in zs_]), 3).tolist()} | T {T} decision {dec} | mean maxP {P.max(1).mean():.3f} | unique glyphs: argmax {len(np.unique(A['assign_sinkhorn_argmax']))} mbr {len(np.unique(A['assign_mbr']))} | "
    f"argmax==mbr {(A['assign_sinkhorn_argmax'] == A['assign_mbr']).mean():.3f} argmax==hung {(A['assign_sinkhorn_argmax'] == A['assign_hungarian']).mean():.3f} | init argmax == final argmax {(LL0.argmax(1) == LL.argmax(1)).mean():.3f}"
    + "".join(f" | agree with {f}: {(np.load(D_ + f)['assign'] == a).mean():.3f}" for f in (f"t2_{m}.npz",) if os.path.exists(D_ + f)))
