"""Shared, leak-free local validation & exact official CUDA OCF benchmark harness
for Task 2 (cross-day 4-rep seen) and Task 3 (within-session 1-rep seen)."""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Kaggle data" / "siclink_chinese_character_decoding_dataset"
sys.path.insert(0, str(ROOT / "baseline"))
from src.ocf.score import score as official_ocf_score  # noqa: E402

N_IMAGES = 2748
N_UNITS = {"mice1": 134, "mice2": 78}
SESSIONS = ("session1", "session2", "session3", "session4")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

_CACHE_IMGS = None


def load_images():
    """Return raw_u8 (2748,64,64), bin_f32 (2748,64,64) in {0,1}, bin_u8 {0,255}."""
    global _CACHE_IMGS
    if _CACHE_IMGS is None:
        with np.load(DATA_DIR / "train" / "pictures.npz", allow_pickle=False) as f:
            raw = f["images"].copy()
        bf = (raw >= 128).astype(np.float32)
        bu = (bf * 255.0).astype(np.uint8)
        _CACHE_IMGS = (raw, bf, bu)
    return _CACHE_IMGS


def load_mouse_train_bin(mouse: str, bin_ms: int = 5, sr_hz: int = 30000, window_ms: int = 250):
    """Load all 4 training sessions for one mouse sorted by image id.
    Returns float32 array of shape (4, 2748, 4, U, n_bins).
    """
    n_units = N_UNITS[mouse]
    n_bins = window_ms // bin_ms
    spb = (sr_hz * bin_ms) // 1000
    out = np.zeros((4, N_IMAGES, 4, n_units, n_bins), dtype=np.float32)
    for si, sess in enumerate(SESSIONS):
        path = DATA_DIR / "train" / mouse / f"{sess}.npz"
        with np.load(path, allow_pickle=False) as d:
            labels = d["target"]
            trials = np.repeat(np.arange(len(labels)), np.diff(d["trial_ptr"]))
            bins = np.clip(d["spike_samples"] // spb, 0, n_bins - 1)
            counts = np.zeros((len(labels), n_units, n_bins), dtype=np.float32)
            np.add.at(counts, (trials, d["unit_index"], bins), 1.0)
        order = np.argsort(labels, kind="stable")
        out[si] = counts[order].reshape(N_IMAGES, 4, n_units, n_bins)
    return out


def load_mouse_task2_test_bin(mouse: str, bin_ms: int = 5, sr_hz: int = 30000, window_ms: int = 250):
    """Load unlabeled Task 2 session5 for one mouse: returns (sids, (2748, 4, U, n_bins))."""
    n_units = N_UNITS[mouse]
    n_bins = window_ms // bin_ms
    spb = (sr_hz * bin_ms) // 1000
    path = DATA_DIR / "test" / "task2" / mouse / "session5.npz"
    with np.load(path, allow_pickle=False) as d:
        sids = [str(s) for s in d["sample_ids"]]
        n_trials = len(d["trial_ptr"]) - 1
        trials = np.repeat(np.arange(n_trials), np.diff(d["trial_ptr"]))
        bins = np.clip(d["spike_samples"] // spb, 0, n_bins - 1)
        counts = np.zeros((n_trials, n_units, n_bins), dtype=np.float32)
        np.add.at(counts, (trials, d["unit_index"], bins), 1.0)
    return sids, counts.reshape(N_IMAGES, 4, n_units, n_bins)


def load_mouse_task3_test_bin(mouse: str, sess: str, bin_ms: int = 5, sr_hz: int = 30000, window_ms: int = 250):
    """Load unlabeled Task 3 single-trial block: returns (sids, (2748, U, n_bins))."""
    n_units = N_UNITS[mouse]
    n_bins = window_ms // bin_ms
    spb = (sr_hz * bin_ms) // 1000
    path = DATA_DIR / "test" / "task3" / mouse / f"{sess}.npz"
    with np.load(path, allow_pickle=False) as d:
        sids = [str(s) for s in d["sample_ids"]]
        n_trials = len(d["trial_ptr"]) - 1
        trials = np.repeat(np.arange(n_trials), np.diff(d["trial_ptr"]))
        bins = np.clip(d["spike_samples"] // spb, 0, n_bins - 1)
        counts = np.zeros((n_trials, n_units, n_bins), dtype=np.float32)
        np.add.at(counts, (trials, d["unit_index"], bins), 1.0)
    return sids, counts


def load_mouse_train_spikes_raw(mouse: str):
    """Load raw spike timestamps (ms) per session, image, repeat for fine-resolution experiments.
    Returns list of 4 dicts with keys 'spike_samples', 'unit_index', 'trial_ptr', 'target' sorted by target.
    """
    out = []
    for sess in SESSIONS:
        path = DATA_DIR / "train" / mouse / f"{sess}.npz"
        with np.load(path, allow_pickle=False) as d:
            out.append({k: d[k] for k in d.keys()})
    return out


def eval_similarity(sim: np.ndarray, true_idx: np.ndarray = None, assign: np.ndarray = None, ocf_n: int = 0, batch_size: int = 64):
    """Compute retrieval metrics from (N, 2748) similarity/probability matrix.
    If true_idx is None, assumes row i corresponds to class i.
    If ocf_n > 0, also computes exact official CUDA OCF on the first ocf_n (or all if >=N) stratified samples.
    """
    N = sim.shape[0]
    if true_idx is None:
        true_idx = np.arange(N)
    diag = sim[np.arange(N), true_idx][:, None]
    ranks = np.sum(sim > diag, axis=1) + 1
    pred = assign if assign is not None else np.argmax(sim, axis=1)
    res = {
        "top1": float((pred == true_idx).mean()),
        "raw_top1": float((ranks == 1).mean()),
        "top5": float((ranks <= 5).mean()),
        "top20": float((ranks <= 20).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "mean_rank": float(ranks.mean()),
        "unique": int(len(np.unique(pred))),
    }
    if ocf_n > 0:
        _, bin_f32, _ = load_images()
        if ocf_n >= N:
            idx = np.arange(N)
        else:
            # Deterministic evenly-spaced subset across all 2748 images
            idx = np.linspace(0, N - 1, ocf_n, dtype=int)
        preds_img = bin_f32[pred[idx]]
        tgts_img = bin_f32[true_idx[idx]]
        sc = official_ocf_score(preds_img, tgts_img, device="cuda:0", batch_size=batch_size)
        res["ocf"] = float(sc.mean())
        res["ocf_n"] = int(len(idx))
    return res


def score_images_ocf(preds_f32: np.ndarray, true_idx: np.ndarray = None, batch_size: int = 64):
    """Exact official CUDA OCF for arbitrary grayscale [0,1] predictions."""
    _, bin_f32, _ = load_images()
    if true_idx is None:
        true_idx = np.arange(len(preds_f32))
    sc = official_ocf_score(np.clip(preds_f32, 0.0, 1.0), bin_f32[true_idx], device="cuda:0", batch_size=batch_size)
    return float(sc.mean())


if __name__ == "__main__":
    raw, bf, bu = load_images()
    idx = np.linspace(0, N_IMAGES - 1, 500, dtype=int)
    rng = np.random.default_rng(0)
    perm = rng.permutation(N_IMAGES)
    print(f"Device: {DEVICE}")
    print("OCF exact crisp {0,1}:", score_images_ocf(bf[idx], idx))
    print("OCF anti-aliased raw/255:", score_images_ocf(raw[idx].astype(np.float32) / 255.0, idx))
    print("OCF random wrong char:", score_images_ocf(bf[perm[idx]], idx))
    mean_img = np.broadcast_to(bf.mean(0, keepdims=True), (len(idx), 64, 64)).copy()
    print("OCF constant mean image:", score_images_ocf(mean_img, idx))
    print("OCF constant mean image >0.15:", score_images_ocf((mean_img > 0.15).astype(np.float32), idx))
    print("OCF constant mean image *2.0 clip:", score_images_ocf(np.clip(mean_img * 2.0, 0, 1), idx))
    print("OCF blank black:", score_images_ocf(np.zeros((len(idx), 64, 64), dtype=np.float32), idx))
