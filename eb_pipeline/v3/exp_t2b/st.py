"""self-training from an external-encoder EB template. usage: st.py mouse s enc tag '{json self_train overrides}'
enc: mt | cnn | stack | 'cnn:0.6,mt:0.4' (blend of exp_enc b5_*_cf, mean over SOURCE-session readouts; mt = own cross-fitted multitask ridge)"""
from t2b import *
import json
def get_enc(m, s, spec, b):
    P = np.load(f"/home/user/work/exp_enc/pred_{m}.npz"); e = 0
    for part in spec.split(","):
        k, w = (part.split(":") + ["1"])[:2]
        e = e + float(w) * (b["e_cf"] if k == "mt" else P[f"b5_{k}_cf"][[q for q in b["src"] if q < 4]].mean(0).astype(np.float64))
    return e
def make(m, s, spec):
    b = base(m, s); d = build(m, s); e = get_enc(m, s, spec, b); pooled = b["pooled"]; n = len(b["src"]) * 4; sig = np.diag(b["Sw"])
    tau2 = np.clip(((pooled - e) ** 2).mean(0) - sig / n, 1e-5, None); k = tau2 / (tau2 + sig / n)
    d["T"] = e + k * (pooled - e); d["tpost"] = tau2 * (1 - k); d["e"] = e; return d
if __name__ == "__main__":
    m, s, spec, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; over = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    d = make(m, s, spec); N = len(d["T"]); truth = np.arange(N) if s < 4 else None; t0 = time.time()
    LL, Tt, hist = run_st(m, d, truth=truth, **over)
    P = objectives(LL, T=over.get("temp", CFG[m]["temp"]))[2]; ps = P.argmax(1)
    if s < 4: log(f"[st {m} s{s+1} enc={spec} {over}] top1/round {np.round(hist, 4).tolist()} | hungarian {(hung(LL) == truth).mean():.4f} sinkhorn-argmax {(ps == truth).mean():.4f} meanmaxP {P.max(1).mean():.3f} ({time.time()-t0:.0f}s)")
    else: log(f"[st {m} s5 enc={spec} {over}] ref-agree argmax {refagree(m, LL.argmax(1))[0]:.4f} sinkhorn-argmax {refagree(m, ps)[0]:.4f} meanmaxP {P.max(1).mean():.3f} ({time.time()-t0:.0f}s)")
    np.savez_compressed(D_ + f"st_{m}_{s}_{tag}.npz", LL=LL.astype(np.float32), Tt=Tt.astype(np.float32))
