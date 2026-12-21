"""STREAM T2B final recipe.   usage: final.py redecide MOUSE  (re-derive assign/maxP from the saved LL with the current TEMP/DECISION)
       final.py proxy MOUSE S   (S = 0..3: hold out training session S+1, fit on the other 3)
                                     final.py real  MOUSE     (session 5 -> t2_{MOUSE}.npz)
Pipeline (all own code; public release used ONLY in an optional agreement printout):
 1. features: Anscombe sqrt counts, 5 x 42 ms bins (40-250 ms), z-scored per session (target session on its own unlabeled trials)
 2. shift-aware multitask-ridge encoder on Gabor-energy PCs (senc.py): every source session has its own glyph position (dx,dy);
    one encoder is fitted on (features of the glyph at session k's position, session-k char means) stacked over the source sessions
 3. label-free position of the target session (tshift.py): mixture marginal likelihood over a +-4 px grid, sub-pixel refined
 4. template = EB( WCNN2 * ENC2 CNN with per-session spatial transform, source-session readouts evaluated at the target transform
                      (exp_enc2/s5_{mouse}.npz; cross-fitted over chars; real session 5: ENC2's label-free fitted transform)
                  + WCNN * exp_enc round-1 CNN (cross-fitted, source-session readouts, position-blurred)
                  + (1-WCNN2-WCNN) * shift-aware ridge encoder at the target position,
                  shrunk towards the pooled training-trial residual, scalar per feature )
 5. leave-one-trial-out self-training of a target-session map (exp_t2/selftrain.py: per-unit gain, per-source-session deviation encoders,
    ridge delta on multitask features computed at the target position); no row is scored against a map fitted on itself
 6. Gaussian LL (0.5-shrunk noise covariance) -> Sinkhorn(TEMP) -> decision (DECISION)."""
from t2s import *
from tshift import target_shift
sys.path.insert(0, "/home/user/work/exp_t3")
WCNN2, WCNN = float(os.environ.get("WCNN2", 0.5)), float(os.environ.get("WCNN", 0.25))   # encoder blend: ENC2 CNN(STN) @target transform, round-1 CNN, rest = shift-aware ridge
TAGX = os.environ.get("TAGX", "")
TEMP = {"mice1": 2.0, "mice2": 1.5}          # Sinkhorn temperature, NLL-calibrated on the held-out-session proxies (see results.md)
DECISION = {"mice1": "mbr", "mice2": "argmax"}  # mice1: unconstrained MBR with the OCF utility matrix (+1.4/+1.7 OCF on 2 proxies); mice2: Sinkhorn-argmax
def run(m, s):
    sh, surf = target_shift(m, s); log(f"[final {m} s{s+1}] label-free target position (dx,dy) = ({sh[0]:+.2f},{sh[1]:+.2f}); source positions {np.round(fit(m, s)['shifts'], 2).tolist()}")
    d = build_s(m, s, sh, wcnn=WCNN, wcnn2=WCNN2); N = len(d["T"]); truth = np.arange(N) if s < 4 else None
    LL0 = ll0(d); LL, Tt, hist = run_st(m, d, truth=truth)
    return LL0, LL, hist, sh
if __name__ == "__main__":
    from decide import decide, sinkhorn_posterior
    mode, m = sys.argv[1], sys.argv[2]; gl = glyphs(); t0 = time.time()
    if mode == "proxy":
        s = int(sys.argv[3]); LL0, LL, hist, sh = run(m, s); truth = np.arange(len(LL)); P = sinkhorn_posterior(LL, TEMP[m], iters=60)
        log(f"[final proxy {m} s{s+1} wcnn2={WCNN2} wcnn={WCNN}] init top1 {(LL0.argmax(1) == truth).mean():.4f} | top1/round {np.round(hist, 4).tolist()} | hungarian {(hung(LL) == truth).mean():.4f} sinkhorn-argmax(T={TEMP[m]}) {(P.argmax(1) == truth).mean():.4f} mean maxP {P.max(1).mean():.3f} ({time.time()-t0:.0f}s)")
        np.savez_compressed(D_ + f"proxy_{m}_s{s+1}{TAGX}.npz", LL=LL.astype(np.float32), LL0=LL0.astype(np.float32), shift=np.array(sh))
    else:
        if mode == "redecide":   # re-derive assignments / maxP / temperature from the saved LL (no refit)
            z = np.load(D_ + f"t2_{m}{TAGX}.npz"); LL0, LL, sh = z["LL_init"].astype(np.float64), z["LL"].astype(np.float64), z["shift_dxdy"]
        else: LL0, LL, hist, sh = run(m, 4)
        o = decide(LL, gl, mode=DECISION[m], T=TEMP[m]); P = sinkhorn_posterior(LL, TEMP[m], iters=80); ids = np.load(O + f"t2_{m}_5.npz")["ids"]
        a_arg = P.argmax(1); a_mh = decide(LL, gl, mode="mbr_hung", T=TEMP[m])["assign"]; a_h = hung(LL); a_mbr = decide(LL, gl, mode="mbr", T=TEMP[m])["assign"]
        np.savez_compressed(D_ + f"t2_{m}{TAGX}.npz", LL=LL.astype(np.float32), LL_init=LL0.astype(np.float32), ids=ids, sample_ids=np.array([f"test_task2_pic{i}" for i in ids]),
                            assign=o["assign"], assign_sinkhorn_argmax=a_arg, assign_mbr_hung=a_mh, assign_mbr=a_mbr, assign_hungarian=a_h, maxP=P.max(1).astype(np.float32), temperature=TEMP[m], shift_dxdy=np.array(sh))
        log(f"[final real {m} s5 wcnn2={WCNN2} wcnn={WCNN}] saved t2_{m}.npz | mean maxP {P.max(1).mean():.3f} | unique glyphs in assign {len(np.unique(o['assign']))} | agreement between argmax and mbr_hung {(a_arg == a_mh).mean():.3f} ({time.time()-t0:.0f}s)")
        if len(sys.argv) > 3 and sys.argv[3] == "yardstick" and mode == "real":   # external yardstick only (public release crisp rows); never used by the pipeline
            log(f"   yardstick agreement with public-release crisp rows: init argmax {refagree(m, LL0.argmax(1))[0]:.4f} | final argmax {refagree(m, LL.argmax(1))[0]:.4f} sinkhorn-argmax {refagree(m, a_arg)[0]:.4f} mbr_hung {refagree(m, a_mh)[0]:.4f} hungarian {refagree(m, a_h)[0]:.4f} (n={refagree(m, a_h)[1]})")
