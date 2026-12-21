"""STREAM T2C final recipe (Task 2: session 5, seen chars, 4 trials, 2748-way).
usage: final.py all MOUSE [TAG]       REGENERATE THE DELIVERABLE: both views (real) + combine -> t2_{MOUSE}.npz   (default TAG ens3)
       [HEAD=w4] final.py proxy MOUSE [TAG]   clean held-out-session proxy, one view: target = train session 4, encoders that never saw session 4
       [HEAD=w4] final.py real  MOUSE [TAG]   session 5, one view -> realLL_{MOUSE}_{TAG}[_w4].npz
       final.py combine MOUSE [TAG]   mean of the per-view LLs -> Sinkhorn -> decisions -> t2_{MOUSE}.npz
       final.py redecide MOUSE        re-derive the assignments from the saved LL
(needs cache/g2_{MOUSE}_{3|4}.npz from mkg.py = exp_t2b shift-aware ridge products; proxy of the 2 views combined: comb.py)
Recipe
 1. features: Anscombe sqrt counts in 5 bins (40-250 ms), z-scored per session; the target block on its own unlabeled trials.
 2. encoder: ENC2 STN-CNN(s) trained IN-SAMPLE on all 2748 chars of the source sessions (legitimate: Task-2 chars are seen chars).
 3. label-free target transform (dx, dy, log-scale): marginal likelihood of the 4-trial row means over all candidates, integer grid then
    sub-pixel + scale coordinate search (lib2c.fit_delta).
 4. template T0 = Enc_t + G * mean_s(Y_s - Enc_s), Enc = 0.8 CNN (mean of the source-session readouts at the target transform; source
    sessions: own transform) + 0.2 exp_t2b shift-aware Gabor ridge (cross-fitted, at its own label-free target position; cache/g2_*.npz
    made by mkg.py). G = per-feature EB shrinkage; signal variance from cross-session products of the residuals.
 5. leave-one-trial-out self-training of a target-session map (st2c.self_train2): per-unit gain/bias + per-unit ridge on the masked-pooled
    CNN channel activations at the target transform ("readout slot") + ridge delta on exp_t2b's multitask Gabor features at the target
    position; soft assignments by Sinkhorn of the other 3 trials of each row.
 6. Gaussian LL (0.5-shrunk within-row noise covariance of the target block /4 + model-error diag).
 7. steps 1-6 once per feature view: b5 (5 x 42 ms) and w4 (4 windows; CNN only, no Gabor-ridge blend); final LL = mean of the two view LLs
    -> Sinkhorn(TEMP) -> decision."""
from st2c import *
sys.path.insert(0, "/home/user/work/exp_t3")
E3 = "/home/user/work/exp_enc3/models/"; GB = "/home/user/work/exp_gpu/dl/siclink-enc-blind/models/"; GA = "/home/user/work/exp_gpu/dl/siclink-enc-all/models/"
SETS = {  # tag -> (proxy models: session-4-blind, real models: all sessions); all in-sample over chars
    "enc2": ([E2 + "nos4_f-1_s0.pt"], [E2 + "p1_f-1_s0.pt"]),
    # 3 session-4-blind in-sample models (enc2 30 ep, own seed-1 30 ep, enc3 45 ep) vs 3 all-session in-sample models (30, 45, 45 ep)
    # Kaggle-GPU models of exp_gpu (a48 120 ep, b64 60 ep): 8 session-4-blind (4 seeds x 2 cores) vs 12 all-session (6 seeds x 2 cores);
    # order: 2 a48 first (slot features), first 4 = delta fit
    "gpu": ([GB + f"nos4_{c}_f-1_s{s}.pt" for c, s in (("a48", 0), ("a48", 1), ("b64", 0), ("b64", 1), ("a48", 2), ("a48", 3), ("b64", 2), ("b64", 3))],
            [GA + f"all_{c}_f-1_s{s}.pt" for c, s in (("a48", 0), ("a48", 1), ("b64", 0), ("b64", 1), ("a48", 2), ("a48", 3), ("b64", 2), ("b64", 3), ("a48", 4), ("a48", 5), ("b64", 4), ("b64", 5))]),
    "ens3": ([E2 + "nos4_f-1_s0.pt", D_ + "models/nos4in_f-1_s1.pt", E3 + "nos4_a48_s0.pt"], [E2 + "p1_f-1_s0.pt", E3 + "all_a48_s0.pt", E3 + "all_a48_s2.pt"]),
}
TEMP = {"mice1": 1.5, "mice2": 1.5}; DECISION = {"mice1": "argmax", "mice2": "argmax"}   # two-view proxies: NLL flat 1.5-2.0, mean maxP - acc = +.03 / +.01 at 1.5; MBR not better than Sinkhorn-argmax
ST = {"mice1": dict(rounds=6, temp=2.0, lamB=3000.0, lamG=5e5, xfit=0), "mice2": dict(rounds=6, temp=2.0, lamB=3000.0, lamG=5e5, xfit=0)}
WR = float(os.environ.get("WR", 0.2))          # weight of exp_t2b's cross-fitted shift-aware Gabor ridge in the encoder blend (0.8 in-sample CNN)
VIEWS = ("b5", "w4")   # feature views whose final LLs are averaged
NB_SLOT = 96      # pooled-channel slot features: first NB_SLOT columns (48 per model)
def run(m, t, files, tag, st=True, delta=None):
    global WR
    if os.environ.get("DELTA"): delta = [float(v) for v in os.environ["DELTA"].split(",")]; tag = tag + "_d" + os.environ["DELTA"].replace(",", "_")   # T2D: forced target transform (own prep cache)
    if HEAD != "b5": WR = 0.0      # the Gabor ridge exists for the b5 view only
    d = load(m, t); p = prep_any(m, t, tag, files, delta=delta); ns = len(d["src"]); h = p["h"]; g = np.load(D_ + f"cache/g2_{m}_{t}.npz")   # g2: python mkg.py MOUSE T
    Es, Et = p["own"].astype(np.float64), p["E"][:ns].mean(0).astype(np.float64)
    if WR > 0: Es = (1 - WR) * Es + WR * g["ridge_src"].astype(np.float64); Et = (1 - WR) * Et + WR * g["ridge_t"].astype(np.float64)
    res = d["Y"] - Es
    tau2 = np.maximum(np.mean([(res[a] * res[b]).mean(0) for a in range(ns) for b in range(ns) if a < b], 0), 0); sig = d["V"].mean(0) / (4 * ns); G = tau2 / (tau2 + sig)
    T0 = Et + G * res.mean(0); LL0 = loglik(d["xt"].mean(1), T0, whitener(d["C"], h))
    if not st: return d, p, LL0, LL0, []
    LL, Tt, hist = self_train2(d, T0, h, B=p["B"][:, :, :NB_SLOT], G=g["G2"].astype(np.float64), truth=d["truth"], verbose=1, tag=f"{m} t{t} {tag}", **ST[m])
    return d, p, LL0, LL, hist
if __name__ == "__main__":
    from decide import decide, sinkhorn_posterior
    mode, m = sys.argv[1], sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else "ens3"; t0 = time.time(); gl = np.load("/home/user/data/official/train/pictures.npz")["images"] >= 128
    if mode == "proxy":
        d, p, LL0, LL, hist = run(m, 3, SETS[tag][0], tag + "_blind"); truth = d["truth"]
        log(f"[final proxy {m} s4 {tag}] delta {np.round(p['delta'], 3).tolist()} | init {fmt(metrics(LL0, truth, Ts=(1.5,)))} | final {fmt(metrics(LL, truth, Ts=(1.0, 1.5, 2.0), do_hung=True))} | hist {np.round(hist, 4).tolist()} ({time.time()-t0:.0f}s)")
        np.savez_compressed(D_ + f"proxy_{m}_s4_{tag}{os.environ.get('SUF', '')}{HS}.npz", LL=LL.astype(np.float32), LL0=LL0.astype(np.float32), truth=truth, delta=p["delta"])
    elif mode == "real":      # one view (env HEAD = b5 | w4) -> realLL_{m}_{tag}[_w4].npz
        d, p, LL0, LL, hist = run(m, 4, SETS[tag][1], tag + "_real")
        np.savez_compressed(D_ + f"realLL_{m}_{tag}{os.environ.get('SUF', '')}{HS}.npz", LL=LL.astype(np.float32), LL0=LL0.astype(np.float32), ids=d["ids"], delta=p["delta"], models=np.array(SETS[tag][1]))
        log(f"[final real {m} s5 {tag} view {HEAD}] delta (dx,dy,logscale) {np.round(p['delta'], 3).tolist()} | init argmax == final argmax {(LL0.argmax(1) == LL.argmax(1)).mean():.3f} ({time.time()-t0:.0f}s)")
    elif mode == "all":     # both views (subprocesses, the view is an import-time setting), then combine
        import subprocess
        for v in VIEWS: subprocess.run([sys.executable, os.path.abspath(__file__), "real", m, tag], env=dict(os.environ, HEAD=v), check=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), "combine", m, tag], check=True)
    else:                   # combine: mean of the per-view LLs -> Sinkhorn(TEMP) -> decisions -> t2_{m}.npz ; redecide: same from the saved LL
        if mode == "redecide": z = dict(np.load(D_ + f"t2_{m}.npz")); LL0, LL, ids = z["LL_init"].astype(np.float64), z["LL"].astype(np.float64), z["ids"]; extra = {k: z[k] for k in ("delta", "delta_w4", "models", "views") if k in z}
        else:
            zs_ = [np.load(D_ + f"realLL_{m}_{tag}{'' if v == 'b5' else '_' + v}.npz") for v in VIEWS]; ids = zs_[0]["ids"]; assert all((z["ids"] == ids).all() for z in zs_)
            LL = np.mean([z["LL"].astype(np.float64) for z in zs_], 0); LL0 = np.mean([z["LL0"].astype(np.float64) for z in zs_], 0)
            extra = dict(delta=zs_[0]["delta"], delta_w4=zs_[-1]["delta"], models=zs_[0]["models"], views=np.array(VIEWS))
        P = sinkhorn_posterior(LL, TEMP[m], iters=80); a_arg = P.argmax(1); a_mbr = decide(LL, gl, mode="mbr", T=TEMP[m])["assign"]; a = a_mbr if DECISION[m] == "mbr" else a_arg
        assert np.isfinite(LL).all() and (ids == np.load(O + f"t2_{m}_5.npz")["ids"]).all()
        np.savez_compressed(D_ + f"t2_{m}.npz", LL=LL.astype(np.float32), LL_init=LL0.astype(np.float32), ids=ids, sample_ids=np.array([f"test_task2_pic{i}" for i in ids]), assign=a,
                            assign_sinkhorn_argmax=a_arg, assign_mbr=a_mbr, maxP=P.max(1).astype(np.float32), temperature=TEMP[m], **extra)
        log(f"[final {mode} {m} s5 {tag}] delta {np.round(extra['delta'], 3).tolist()} / w4 {np.round(extra.get('delta_w4', extra['delta']), 3).tolist()} | T {TEMP[m]} mean maxP {P.max(1).mean():.3f} | unique glyphs: argmax {len(np.unique(a_arg))} mbr {len(np.unique(a_mbr))} | argmax==mbr {(a_arg == a_mbr).mean():.3f} | init argmax == final argmax {(LL0.argmax(1) == LL.argmax(1)).mean():.3f} ({time.time()-t0:.0f}s)")
