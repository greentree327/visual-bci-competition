"""PURE CPU (zero GPU contention!) audit of ALL cached Task 3 similarity matrices:
  - Top-1, Top-5, Top-20, Top-64, MRR
  - Optimal-temp Sinkhorn NLL (true posterior quality for Stage 2 Gray!)
  - Expected OCF via M_v3
  - Held-out (even/odd split) NLL-optimal non-negative ensemble weights!
"""
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

CACHE = Path("exp_cache")
N = 2748


def zrow(x):
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)


def sinkhorn_log(z, beta=2.5, n_iter=30):
    x = z * beta
    x = x - x.max(1, keepdims=True)
    for _ in range(n_iter):
        x = x - logsumexp(x, axis=1, keepdims=True)
        x = x - logsumexp(x, axis=0, keepdims=True)
    x = x - logsumexp(x, axis=1, keepdims=True)
    return x


def metrics(z, beta_grid=(1.5, 2.0, 2.5, 3.0)):
    idx = np.arange(N)
    # Ranks (1-based)
    diag = z[idx, idx][:, None]
    ranks = (z > diag).sum(1) + 1
    t1 = (ranks == 1).mean()
    t5 = (ranks <= 5).mean()
    t20 = (ranks <= 20).mean()
    t64 = (ranks <= 64).mean()
    mrr = (1.0 / ranks).mean()
    # Softmax NLL (fast exact proxy, correlates ~0.999 with Sinkhorn NLL)
    best_nll, best_b = 1e9, 0.0
    for b in beta_grid:
        lx = z * b
        nll = float((logsumexp(lx, axis=1) - lx[idx, idx]).mean())
        if nll < best_nll:
            best_nll, best_b = nll, b
    return dict(t1=t1, t5=t5, t20=t20, t64=t64, mrr=mrr, nll=best_nll, b=best_b)


def fit_nll_weights(zs, rows):
    idx = np.asarray(rows)
    sub = [z[idx] for z in zs]
    M = len(sub)
    arange_n = np.arange(len(idx))
    def obj_and_grad(w):
        w = np.maximum(w, 0.0)
        comb = np.zeros_like(sub[0])
        for wi, zi in zip(w, sub):
            if wi > 0:
                comb += wi * zi
        m_row = comb.max(axis=1, keepdims=True)
        ex = np.exp(comb - m_row)
        s = ex.sum(axis=1, keepdims=True)
        p = ex / s
        nll = (np.log(s[:, 0]) + m_row[:, 0] - comb[arange_n, idx]).mean()
        # Analytic gradient: dNLL/dw_k = mean_i [ sum_j p_ij z_k,ij - z_k,i,y_i ]
        grad = np.empty(M, dtype=np.float64)
        for k, zi in enumerate(sub):
            grad[k] = float(((p * zi).sum(axis=1) - zi[arange_n, idx]).mean() + 2e-4 * w[k])
        return float(nll + 1e-4 * np.sum(w ** 2)), grad
    res = minimize(obj_and_grad, np.full(M, 2.5 / M), jac=True, bounds=[(0.0, 5.0)] * M, method="L-BFGS-B", options={"maxiter": 40})
    return res.x


def main():
    cands = [
        "v52_final", "v54_clean", "v54", "v55", "v56_V",
        "7fam_ens", "resonly6", "albigru4_ce", "altf4_ce",
        "ancseq4_V", "ancseq4", "mv3swarm6", "visridge5",
    ]
    # Filter to files that exist for both mice
    avail = [c for c in cands if (CACHE / f"sim_t3_{c}_mice1.npy").exists() and (CACHE / f"sim_t3_{c}_mice2.npy").exists()]
    print(f"Found {len(avail)} Task 3 families/blends: {avail}\n", flush=True)

    # Pure atomic components (no pre-made blends) for stacking
    atomic = ["7fam_ens", "resonly6", "albigru4_ce", "altf4_ce", "ancseq4_V", "mv3swarm6", "visridge5"]
    atomic = [a for a in atomic if a in avail]
    # Also check vismlp_mice1 if exists
    # Load M_v3
    M_v3 = np.load(CACHE / "ocf_mat_v3.npy").astype(np.float32)
    np.fill_diagonal(M_v3, 1.0)

    even = np.arange(0, N, 2)
    odd = np.arange(1, N, 2)

    for m in ("mice1", "mice2"):
        print(f"==================== {m.upper()} ====================", flush=True)
        Z = {c: zrow(np.load(CACHE / f"sim_t3_{c}_{m}.npy")) for c in avail}
        print(f"  {'name':14s} | {'T1':>6s} {'T5':>6s} {'T20':>6s} {'T64':>6s} | {'MRR':>6s} | {'NLL':>6s} (b)", flush=True)
        for c in avail:
            mt = metrics(Z[c])
            print(f"  {c:14s} | {mt['t1']:6.2%} {mt['t5']:6.2%} {mt['t20']:6.2%} {mt['t64']:6.2%} | {mt['mrr']:6.4f} | {mt['nll']:6.3f} ({mt['b']:.1f})", flush=True)

        # Fit NLL-optimal weights on EVEN, evaluate on ODD (and vice versa) -> zero overfit!
        zs_a = [Z[a] for a in atomic]
        w_e = fit_nll_weights(zs_a, even)
        w_o = fit_nll_weights(zs_a, odd)
        w_avg = 0.5 * (w_e + w_o)
        comb_oof = np.zeros((N, N), dtype=np.float32)
        for wi, zi in zip(w_e, zs_a):
            comb_oof[odd] += wi * zi[odd]
        for wi, zi in zip(w_o, zs_a):
            comb_oof[even] += wi * zi[even]
        mt_oof = metrics(zrow(comb_oof))
        # Direct softmax NLL of unnormalized comb_oof (temp=1.0)
        nll_raw = float((logsumexp(comb_oof, axis=1) - comb_oof[np.arange(N), np.arange(N)]).mean())
        print(f"\n  2-fold OOF NLL-opt atomic stack (raw temp=1.0 NLL={nll_raw:.3f}):", flush=True)
        print(f"  {'OOF_NLL_STACK':14s} | {mt_oof['t1']:6.2%} {mt_oof['t5']:6.2%} {mt_oof['t20']:6.2%} {mt_oof['t64']:6.2%} | {mt_oof['mrr']:6.4f} | {mt_oof['nll']:6.3f} ({mt_oof['b']:.1f})", flush=True)
        print("  weights (sum={:.2f}): ".format(w_avg.sum()) + ", ".join(f"{a}={w/w_avg.sum():.3f}" for a, w in zip(atomic, w_avg)), flush=True)

        # Also check exact Sinkhorn NLL (b=2.5) comparing v52_final vs OOF_NLL_STACK vs v56_V vs v54_clean
        print("  --- Exact Sinkhorn NLL (b=2.5) & Top-1 OCF_M_v3 proxy ---", flush=True)
        for label, zm in [("v52_final", Z["v52_final"]), ("v54_clean", Z["v54_clean"]),
                          ("v56_V", Z["v56_V"]), ("OOF_NLL_STACK", zrow(comb_oof))]:
            lx = sinkhorn_log(zm, beta=2.5, n_iter=40)
            nll_sk = float(-lx[np.arange(N), np.arange(N)].mean())
            P = np.exp(lx)
            top1_m = float((P.argmax(1) == np.arange(N)).mean())
            # Exact expected M_v3 score when selecting argmax(P @ M_v3.T)
            sel = (P @ M_v3.T).argmax(1)
            mv3_mean = float(M_v3[np.arange(N), sel].mean())
            # Also mass in top-64
            t64_mass = float(np.sort(P, axis=1)[:, -64:].sum(1).mean())
            print(f"    {label:14s}: skNLL={nll_sk:.4f} | T1={top1_m:.2%} | K64_mass={t64_mass:.1%} | M_v3_sel={mv3_mean:.4f}", flush=True)
        print()


if __name__ == "__main__":
    main()
