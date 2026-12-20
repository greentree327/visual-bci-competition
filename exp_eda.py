import json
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
    # Also check raw label ordering (to see if trials are interleaved or grouped)
    order = np.argsort(labels, kind="stable")
    return counts[order].reshape(N_IMAGES, 4, n_units, n_bins), labels


def load_test_counts(path, n_units, bin_ms=5, sr_hz=30000, window_ms=250):
    n_bins = window_ms // bin_ms
    spb = (sr_hz * bin_ms) // 1000
    with np.load(path, allow_pickle=False) as d:
        sample_ids = d["sample_ids"]
        group_ptr = d["group_ptr"]
        trial_ptr = d["trial_ptr"]
        spike_samples = d["spike_samples"]
        unit_index = d["unit_index"]
    n_samples = len(sample_ids)
    n_trials = len(trial_ptr) - 1
    trial_to_sample = np.repeat(np.arange(n_samples), np.diff(group_ptr))
    spike_trials = np.repeat(np.arange(n_trials), np.diff(trial_ptr))
    spike_sample_idx = trial_to_sample[spike_trials]
    bins = np.clip(spike_samples // spb, 0, n_bins - 1)
    counts_sum = np.zeros((n_samples, n_units, n_bins), dtype=np.float32)
    np.add.at(counts_sum, (spike_sample_idx, unit_index, bins), 1.0)
    reps = np.diff(group_ptr).astype(np.float32)[:, None, None]
    return counts_sum / np.maximum(reps, 1.0), reps[:, 0, 0], sample_ids


def main():
    with np.load(DATA / "train" / "pictures.npz", allow_pickle=False) as f:
        imgs = f["images"]
    print(f"pictures.npz: shape={imgs.shape}, dtype={imgs.dtype}, min={imgs.min()}, max={imgs.max()}")
    uniq_vals = np.unique(imgs)
    print(f"pictures unique gray levels count={len(uniq_vals)}, frac strictly in {{0,255}}={((imgs==0)|(imgs==255)).mean():.4f}")

    # Check exact duplicate images in pictures.npz!
    flat_bin = (imgs >= 128).reshape(N_IMAGES, -1)
    _, counts = np.unique(flat_bin, axis=0, return_counts=True)
    print(f"Unique binary images in train/pictures.npz: {len(counts)} / {N_IMAGES} (dups: {(counts>1).sum()})")

    for mouse in ("mice1", "mice2"):
        U = N_UNITS[mouse]
        print(f"\n==================== {mouse.upper()} (U={U}) ====================")
        sess_means = []
        sess_rates = []
        sess_stds = []
        sess_raw = []
        for s in ("session1", "session2", "session3", "session4"):
            c, labels = load_train_counts(DATA / "train" / mouse / f"{s}.npz", U, bin_ms=5)
            sess_raw.append(c)
            r_hz = c.sum(axis=-1).mean(axis=(0, 1)) / 0.25  # mean Hz per unit
            std_c = c.sum(axis=-1).std(axis=(0, 1))
            sess_rates.append(r_hz)
            sess_stds.append(std_c)
            sess_means.append(c.mean(axis=1))  # (2748, U, 50)
            print(f"  train/{s}: total_fr={r_hz.sum():.1f} Hz | unit_fr mean={r_hz.mean():.2f} min={r_hz.min():.2f} max={r_hz.max():.2f} | zero_units={(r_hz==0).sum()} | low(<0.5Hz)={(r_hz<0.5).sum()}")

        # Load Task 2 session5 (unlabeled!)
        c5_avg, reps5, sids5 = load_test_counts(DATA / "test" / "task2" / mouse / "session5.npz", U, bin_ms=5)
        r5_hz = c5_avg.sum(axis=-1).mean(axis=0) / 0.25
        print(f"  test/t2/s5: n={len(sids5)} reps={set(reps5.tolist())} total_fr={r5_hz.sum():.1f} Hz | unit_fr mean={r5_hz.mean():.2f} min={r5_hz.min():.2f} max={r5_hz.max():.2f} | zero_units={(r5_hz==0).sum()} | low(<0.5Hz)={(r5_hz<0.5).sum()}")

        # Compare unit firing rate correlation across days (including s5!)
        all_rates = np.stack(sess_rates + [r5_hz], axis=0)  # (5, U)
        rate_corr = np.corrcoef(all_rates)
        print("  Unit mean-FR correlation across days (s1..s5):")
        for i in range(5):
            print(f"    s{i+1}: " + " ".join(f"{rate_corr[i,j]:.3f}" for j in range(5)))

        # Per-unit FR drift ratios s5 / mean(s1..s4)
        mean_14 = np.mean(sess_rates, axis=0) + 1e-6
        ratio_5 = r5_hz / mean_14
        print(f"  s5/mean(s1..4) unit FR ratio percentiles [5,25,50,75,95]: {np.round(np.percentile(ratio_5, [5,25,50,75,95]), 3)}")
        ratio_4 = sess_rates[3] / (np.mean(sess_rates[:3], axis=0) + 1e-6)
        print(f"  s4/mean(s1..3) unit FR ratio percentiles [5,25,50,75,95]: {np.round(np.percentile(ratio_4, [5,25,50,75,95]), 3)}")

        # Compare temporal profile (PSTH across 50 bins of 5ms) across s1..s5!
        psth_s = [m.mean(axis=(0, 1)) for m in sess_means] + [c5_avg.mean(axis=(0, 1))]
        print("  Mean population firing rate per 25ms bin (s1 vs s4 vs s5):")
        for name, p in [("s1", psth_s[0]), ("s4", psth_s[3]), ("s5", psth_s[4])]:
            p25 = p.reshape(10, 5).mean(axis=1) / 0.005
            print(f"    {name}: " + " ".join(f"{v:5.1f}" for v in p25))

        # Temporal SNR (F-ratio / signal variance / total variance) across 5ms bins!
        # Using session1..4 averaged over repeats? No, single-trial variance within-session!
        c0 = sess_raw[0]  # (2748, 4, U, 50)
        # Explainable variance fraction (EV) per 5ms bin across all units:
        # Var(mean_r) - Var_within / 4
        m_r = c0.mean(axis=1)  # (2748, U, 50)
        var_between = m_r.var(axis=0)  # (U, 50)
        var_within = c0.var(axis=1, ddof=1).mean(axis=0)  # (U, 50)
        sig_var = np.maximum(var_between - var_within / 4.0, 0.0)
        snr_bin = (sig_var.sum(axis=0) / np.maximum(var_within.sum(axis=0), 1e-9))
        print("  Single-trial SNR (sig_var / noise_var) per 10ms bin (0..250ms):")
        snr_10 = snr_bin.reshape(25, 2).mean(axis=1)
        for i in range(0, 25, 5):
            print(f"    {i*10:3d}-{(i+5)*10:3d}ms: " + " ".join(f"{v:.4f}" for v in snr_10[i:i+5]))

        # Cross-day stimulus-tuning correlation per unit (s_i vs s_j, summed 40..250ms and 0..250ms!)
        # (2748, U)
        r_full = [m.sum(axis=-1) for m in sess_means]
        r_late = [m[:, :, 8:].sum(axis=-1) for m in sess_means]  # 40..250ms
        r_early = [m[:, :, :8].sum(axis=-1) for m in sess_means]  # 0..40ms
        for label, rr in [("0-250ms", r_full), ("40-250ms", r_late), ("0-40ms", r_early)]:
            corrs_14 = []
            for u in range(U):
                a, b = rr[0][:, u], rr[3][:, u]
                if a.std() > 1e-6 and b.std() > 1e-6:
                    corrs_14.append(np.corrcoef(a, b)[0, 1])
            print(f"  Cross-day s1<->s4 per-unit tuning corr ({label}): mean={np.mean(corrs_14):.4f} median={np.median(corrs_14):.4f} >0.1:{np.mean(np.array(corrs_14)>0.1):.1%} >0.3:{np.mean(np.array(corrs_14)>0.3):.1%}")

        # Pairwise session tuning correlation (mean across units)
        print("  Mean per-unit tuning corr across days (40-250ms):")
        for i in range(4):
            row = []
            for j in range(4):
                cs = [np.corrcoef(r_late[i][:, u], r_late[j][:, u])[0, 1]
                      for u in range(U) if r_late[i][:, u].std() > 1e-6 and r_late[j][:, u].std() > 1e-6]
                row.append(f"{np.mean(cs):.3f}")
            print(f"    s{i+1}: " + " ".join(row))

        # Check within-session split-half tuning corr (r0+r1 vs r2+r3 in s1)
        a_sh = c0[:, :2, :, 8:].mean(axis=1).sum(axis=-1)
        b_sh = c0[:, 2:, :, 8:].mean(axis=1).sum(axis=-1)
        cs_sh = [np.corrcoef(a_sh[:, u], b_sh[:, u])[0, 1] for u in range(U) if a_sh[:, u].std() > 1e-6 and b_sh[:, u].std() > 1e-6]
        print(f"  Within-session s1 split-half (2r vs 2r) tuning corr (40-250ms): mean={np.mean(cs_sh):.4f} median={np.median(cs_sh):.4f}")

        # Check cross-day correlation structure (unit-unit covariance similarity s1..s4 vs s5!)
        # In Task 2, s5 has 2748 4-rep samples; population covariance C_s = X_s^T X_s / N is UNSUPERVISED!
        covs = []
        for m in sess_means + [c5_avg]:
            x = m[:, :, 8:].sum(axis=-1)  # (2748, U)
            x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-5)
            covs.append(np.cov(x, rowvar=False))
        tri = np.triu_indices(U, k=1)
        print("  Population unit-unit corr matrix similarity (off-diag corr, s1..s5):")
        cov_vecs = np.stack([c[tri] for c in covs], axis=0)
        cc = np.corrcoef(cov_vecs)
        for i in range(5):
            print(f"    s{i+1}: " + " ".join(f"{cc[i,j]:.3f}" for j in range(5)))


if __name__ == "__main__":
    main()
