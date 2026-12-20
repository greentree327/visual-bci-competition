from pathlib import Path
import numpy as np

DATA = Path(r"c:\Users\user\Desktop\VIsual BCI competition\Kaggle data\siclink_chinese_character_decoding_dataset")
N_IMAGES = 2748
N_UNITS = {"mice1": 134, "mice2": 78}


def load_train_counts(path, n_units, bin_ms=5, sr_hz=30000, window_ms=250):
    n_bins = window_ms // bin_ms
    spb = (sr_hz * bin_ms) // 1000
    with np.load(path, allow_pickle=False) as d:
        labels = d["target"]
        trials = np.repeat(np.arange(len(labels)), np.diff(d["trial_ptr"]))
        bins = np.clip(d["spike_samples"] // spb, 0, n_bins - 1)
        counts = np.zeros((len(labels), n_units, n_bins), dtype=np.float32)
        np.add.at(counts, (trials, d["unit_index"], bins), 1.0)
    order = np.argsort(labels, kind="stable")
    return counts[order].reshape(N_IMAGES, 4, n_units, n_bins)


def main():
    # 1. Inspect mice2/session4 high-FR unit(s)
    print("=== MICE2/SESSION4 outlier units ===")
    frs = []
    for s in ("session1", "session2", "session3", "session4"):
        c = load_train_counts(DATA / "train/mice2" / f"{s}.npz", 78)
        frs.append(c.sum(-1).mean((0, 1)) / 0.25)
    frs = np.stack(frs)  # (4, 78)
    for u in np.argsort(-frs[3])[:8]:
        print(f"  unit {u:2d}: s1={frs[0,u]:6.2f} s2={frs[1,u]:6.2f} s3={frs[2,u]:6.2f} s4={frs[3,u]:6.2f}")

    # 2. Check trial-by-trial noise correlation between 0-40ms and 50-250ms!
    for mouse in ("mice1", "mice2"):
        U = N_UNITS[mouse]
        c = load_train_counts(DATA / "train" / mouse / "session1.npz", U)  # (2748, 4, U, 50)
        early_pop = c[:, :, :, :8].sum(axis=(2, 3))    # (2748, 4) total spikes in 0-40ms
        late_pop = c[:, :, :, 10:].sum(axis=(2, 3))    # (2748, 4) total spikes in 50-250ms
        # Within-character deviation across the 4 repeats (pure noise/state!)
        de = (early_pop - early_pop.mean(1, keepdims=True)).ravel()
        dl = (late_pop - late_pop.mean(1, keepdims=True)).ravel()
        r_pop = np.corrcoef(de, dl)[0, 1]

        # Per-unit within-char early vs late correlation (auto-correlation/state!)
        ue = c[:, :, :, :8].sum(axis=-1)   # (2748, 4, U)
        ul = c[:, :, :, 10:].sum(axis=-1)  # (2748, 4, U)
        due = (ue - ue.mean(1, keepdims=True)).reshape(-1, U)
        dul = (ul - ul.mean(1, keepdims=True)).reshape(-1, U)
        r_unit = [np.corrcoef(due[:, u], dul[:, u])[0, 1] for u in range(U) if due[:, u].std() > 1e-6 and dul[:, u].std() > 1e-6]

        # Check within-char total population firing rate variance across trials!
        # (Running vs resting!)
        pop_mean = late_pop.mean()
        pop_std = dl.std()
        # Compare variance of trial population rate to Poisson expectation (mean)
        fano_pop = dl.var() / max(pop_mean, 1e-6)
        # Check cross-unit trial noise correlation (first PC of trial-residual matrix!)
        dul_z = (dul - dul.mean(0)) / np.maximum(dul.std(0), 1e-6)
        svals = np.linalg.svd(dul_z, compute_uv=False)
        ev_ratio = (svals[:5] ** 2) / (svals ** 2).sum()

        # Check per-trial spike count autocorrelation across 50ms bins (0-50, 50-100, 100-150, 150-200, 200-250)
        print(f"\n=== {mouse.upper()} STATE / AROUSAL / NOISE ANALYSIS (s1) ===")
        print(f"  Pop spike-count early(0-40ms) vs late(50-250ms) NOISE corr: r = {r_pop:.4f}")
        print(f"  Per-unit early vs late NOISE corr: mean={np.mean(r_unit):.4f}, max={np.max(r_unit):.4f}")
        print(f"  Late pop spike count mean={pop_mean:.1f}, noise_std={pop_std:.1f}, Fano={fano_pop:.2f} (1.0=Poisson!)")
        print(f"  Noise matrix top-5 PC explained variance ratio: {np.round(ev_ratio, 4)}")

        # Check if 0-250ms noise correlation with 0-40ms explains the 1st PC!
        u_svd, _, vt = np.linalg.svd(dul_z, full_matrices=False)
        pc1_score = dul_z @ vt[0]
        print(f"  Corr(noise PC1, early 0-40ms pop rate): {np.corrcoef(pc1_score, de)[0, 1]:.4f}")
        print(f"  Corr(noise PC1, late total pop rate):   {np.corrcoef(pc1_score, dl)[0, 1]:.4f}")

        # Check firing rate stability of top units across s1..s4 tuning corrs
        mats = []
        for s in ("session1", "session2", "session3", "session4"):
            cc = load_train_counts(DATA / "train" / mouse / f"{s}.npz", U)
            mats.append(cc[:, :, :, 8:].mean(1).sum(-1))  # (2748, U)
        # Check exact fraction of variance explained by 1-trial response & 4-trial avg
        # Using s1 r0..r2 vs r3 (Task 3 like!)
        r_bin = c[:, :, :, 8:].sum(-1)  # (2748, 4, U)
        mean_all = r_bin.mean(1)
        # Signal/noise ratio per unit
        vb = mean_all.var(0)
        vw = r_bin.var(1, ddof=1).mean(0)
        ev = np.maximum(vb - vw / 4.0, 0.0) / np.maximum(vb, 1e-9)
        print(f"  Per-unit 4-rep explainable variance (reliability) percentiles [25,50,75,90,99]: {np.round(np.percentile(ev, [25,50,75,90,99]), 3)}")
        print(f"  Units with reliability > 0.2: {(ev>0.2).sum()}/{U}, > 0.5: {(ev>0.5).sum()}/{U}")

        # Check cross-day (s1+s2+s3 mean vs s4 mean) per-unit R2 / corr!
        m123 = (mats[0] + mats[1] + mats[2]) / 3.0
        m4 = mats[3]
        c123_4 = np.array([np.corrcoef(m123[:, u], m4[:, u])[0, 1] for u in range(U) if m123[:, u].std() > 1e-6 and m4[:, u].std() > 1e-6])
        print(f"  s123<->s4 per-unit tuning corr: mean={c123_4.mean():.4f} median={np.median(c123_4):.4f} >0.2:{(c123_4>0.2).mean():.1%} >0.4:{(c123_4>0.4).mean():.1%} max={c123_4.max():.3f}")

        # Check raw trial order in train/s1 — is it consecutive or random?
        with np.load(DATA / "train" / mouse / "session1.npz", allow_pickle=False) as d:
            tgt = d["target"]
            print(f"  train/s1 first 10 target labels: {tgt[:10].tolist()}")
            # Check spike count drift over raw trial index (within-session nonstationarity!)
            trials = np.repeat(np.arange(len(tgt)), np.diff(d["trial_ptr"]))
            t_cnt = np.bincount(trials, minlength=len(tgt)).astype(np.float32)
            # Chunk into 8 segments
            chunks = t_cnt.reshape(8, -1).mean(1) / 0.25
            print(f"  within-session FR drift (8 time chunks, total Hz): {np.round(chunks, 1).tolist()}")


if __name__ == "__main__":
    main()
