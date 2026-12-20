"""merge_v5_gray_submission.py -- Standalone v5.4 + Upgraded Gray Expected-OCF Merger.

Merges:
  - Task 1 (2,720 rows): copied verbatim from an existing verified Task 1 submission zip
    (enforced 64x64 mode='L' binary {0, 255}, 0 blanks).
  - Task 2 (5,496 rows): v5.4 saved sim/sel (sim_t2_s5_{mice1,mice2}.npz) + Sinkhorn(beta=7.5)
    + confidence-gated Batched GPU Gray Expected-OCF (mice1: conf<0.55 K=24 steps=36;
    mice2: conf<0.70 K=32 steps=40; gate_margin=0.005).
  - Task 3 (21,984 rows): v5.4 saved sim/sel (sim_t3_{mice1,mice2}_{session1..4}.npz) +
    Sinkhorn(beta=3.0) + confidence-gated Batched GPU Gray Expected-OCF
    (conf<0.85 K=36 steps=36; gate_margin=0.005).

Zero local module imports (stdlib + numpy + torch + PIL only) so it runs identically on
Google Colab (T4/L4/A100) and local GPUs (including 4 GB RTX 3050 Ti) or CPU.
"""
import argparse
import base64
import csv
import gc
import io
import json
import math
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

GLYPH_SIZE = (64, 64)
N_GLYPHS = 2748
MICE = ("mice1", "mice2")
SESSIONS = ("session1", "session2", "session3", "session4")
EXPECTED_COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}

DEFAULT_BLOCK_CFGS = {
    "task2_mice1": dict(
        beta=7.5, sinkhorn_iters=80, conf_thresh=0.55, top_k=24,
        gray_steps=36, gray_shift_steps=8, gray_lr=0.35,
        gray_border=8, gate_margin=0.005, gray_init="norm_wmean",
    ),
    "task2_mice2": dict(
        beta=7.5, sinkhorn_iters=80, conf_thresh=0.70, top_k=32,
        gray_steps=40, gray_shift_steps=8, gray_lr=0.35,
        gray_border=8, gate_margin=0.005, gray_init="norm_wmean",
    ),
    "task3": dict(
        beta=3.0, sinkhorn_iters=80, conf_thresh=0.85, top_k=36,
        gray_steps=36, gray_shift_steps=8, gray_lr=0.35,
        gray_border=8, gate_margin=0.005, gray_init="norm_wmean",
    ),
}


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def select_gray_batch(device: torch.device, override: int = 0) -> int:
    """Auto-select VRAM-safe batch size: 96 (>=12GB), 64 (8-12GB), 32 (<8GB), 8 (CPU)."""
    if override and int(override) > 0:
        return int(override)
    if device.type != "cuda":
        return 8
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if vram_gb >= 12.0:
        return 96
    if vram_gb >= 8.0:
        return 64
    return 32


def clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _to_tensor(x, dtype, device):
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def zrow(sim: np.ndarray) -> np.ndarray:
    """Row-wise z-score matching v5_core.zrow."""
    arr = np.asarray(sim, dtype=np.float32)
    return (arr - arr.mean(axis=1, keepdims=True)) / np.maximum(arr.std(axis=1, keepdims=True), 1e-6)


# --------------------------------------------------------------------------------------
# 1. Log-domain Sinkhorn posteriors (exact match to v2_task23.py & v5.4 betas)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def sinkhorn_posteriors(loglik, temperature=1.0 / 7.5, n_iter=80, device=None):
    """Log-domain Sinkhorn on exp(loglik / T). Rows sum to 1, columns to N/C."""
    dev = device if device is not None else torch.device("cpu")
    x = _to_tensor(loglik, torch.float32, dev) / float(temperature)
    x = x - x.amax(dim=1, keepdim=True)
    n, c = x.shape
    log_col = float(math.log(n / c))
    for _ in range(int(n_iter)):
        x = x - torch.logsumexp(x, dim=1, keepdim=True)
        x = x - (torch.logsumexp(x, dim=0, keepdim=True) - log_col)
    x = x - torch.logsumexp(x, dim=1, keepdim=True)
    return x.exp()


# --------------------------------------------------------------------------------------
# 2. Differentiable contour (OCF-surrogate) & target bank -- inlined from v2_task23.py
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _contour_ops(size: int, device_str: str):
    """Separable Gaussian derivative operators for scales 1, 2, 4 (zero outside canvas)."""
    r = torch.arange(size, dtype=torch.float64)
    d = r[:, None] - r[None, :]
    ops = []
    for s in (1, 2, 4):
        g = (-0.5 * (d / s).square()).exp() * (d.abs() <= 4 * s)
        g /= g[size // 2].sum().clone()
        ops.extend([g, -d * g / s ** 2, (d.square() / s ** 4 - 1 / s ** 2) * g])
    x = torch.stack(ops).to(device=torch.device(device_str), dtype=torch.float32)
    y = x[[2, 1, 0, 5, 4, 3, 8, 7, 6]]
    return x.transpose(-1, -2).contiguous(), y, x[3]


def contour_fields(images: torch.Tensor, border: int = 8) -> torch.Tensor:
    """images (B, 64, 64) or (B, 1, 64, 64) float in [0,1] -> (B, 3 scales, 4 dirs, H, W)."""
    if images.ndim == 3:
        images = images[:, None]
    x = F.pad(images.float(), [border] * 4)
    horizontal, vertical, _ = _contour_ops(x.size(-1), str(x.device))
    hessian = vertical @ (x @ horizontal)
    yy, xy, xx = hessian.reshape(len(x), 3, 3, *x.shape[-2:]).unbind(2)
    avg = (xx + yy) * 0.5
    return torch.stack([xx, avg + xy, yy, avg - xy], dim=2)


def _blur(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return g @ x @ g


def target_bank(glyphs01: torch.Tensor, border: int = 8):
    """Pre-compute target fields + pooled energies for binary glyphs (B, 64, 64)."""
    t = contour_fields((glyphs01 >= 0.5).float(), border)
    _, _, g = _contour_ops(t.shape[-1], str(t.device))
    return t, _blur(t.square().sum(2), g)


@torch.no_grad()
def precompute_target_bank(glyphs01, border: int = 8, device=None, store_device: str = "cpu",
                           store_dtype=None, batch: int = 256):
    """Precompute (tf_all, te_all) once for all C glyphs, stored on CPU (0 VRAM).
    Uses float16 on CPU when computing on CUDA (~0.5 GB RAM) or float32 on CPU (~1.0 GB RAM);
    batches are always cast back to float32 on `device` inside expected_contour_scores."""
    dev = device if device is not None else torch.device("cpu")
    sdev = torch.device(store_device)
    sdtype = store_dtype if store_dtype is not None else (
        torch.float16 if dev.type == "cuda" else torch.float32
    )
    tfs, tes = [], []
    with torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, len(glyphs01), batch):
            x = _to_tensor(glyphs01[s:s + batch], torch.float32, dev)
            tf, te = target_bank(x, border)
            tfs.append(tf.to(device=sdev, dtype=sdtype))
            tes.append(te.to(device=sdev, dtype=sdtype))
    return torch.cat(tfs, dim=0), torch.cat(tes, dim=0)


def expected_contour_scores(pred, t_fields, t_energy, border: int = 8, shifts: bool = True):
    """Factorised batched sec24 contour_scores.
    pred:     (B, 64, 64) or (B, 1, 64, 64) float in [0, 1] (may require grad)
    t_fields: (B, K, 3, 4, H, W) target fields;  t_energy: (B, K, 3, H, W)
    Returns (B, K) overlap scores in [0, 1]."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = contour_fields(pred, border)
        h = p.shape[-1]
        _, _, g = _contour_ops(h, str(p.device))
        a = _blur(p.square().sum(2), g)[:, None]
        p = p[:, None]
        if shifts:
            wide_t = F.pad(t_fields, (1, 1, 1, 1))
            wide_b = F.pad(t_energy, (1, 1, 1, 1))
            offsets = [(i, j) for i in range(3) for j in range(3)]
        else:
            wide_t, wide_b, offsets = t_fields, t_energy, [(0, 0)]
        agreement = None
        for i, j in offsets:
            shifted = wide_t[..., i:i + h, j:j + h]
            energy = wide_b[..., i:i + h, j:j + h]
            cross = _blur((p * shifted).sum(3), g)
            cos2 = (cross.relu().square() / (a * energy).clamp_min(1e-18)).clamp_max(1)
            agreement = cos2 if agreement is None else torch.maximum(agreement, cos2)
        shared = (torch.minimum(a, t_energy) * agreement).sum((2, 3, 4))
        union = (a + t_energy).sum((2, 3, 4)) - shared
        return torch.where(union > 0, shared / union.clamp_min(1e-12), torch.ones_like(union))


def optimize_gray_images(cand_idx, cand_w, glyph_t, crisp_idx, cfg, target_cache=None):
    """Optimize continuous [0,1]^(64x64) gray images maximizing weighted expected contour score.
    Returns (gray_u8 (B,64,64) uint8 tensor, e_gray (B,), e_crisp (B,))."""
    border = int(cfg["gray_border"])
    n_steps = int(cfg["gray_steps"])
    shift_from = n_steps - int(cfg["gray_shift_steps"])
    B, K = cand_idx.shape
    dev = glyph_t.device
    flat_idx = cand_idx.reshape(-1)
    t_imgs = glyph_t[flat_idx]
    with torch.no_grad():
        if target_cache is not None:
            tf_all, te_all = target_cache
            idx_c = flat_idx.to(tf_all.device)
            tf = tf_all[idx_c].to(device=dev, dtype=torch.float32, non_blocking=True)
            te = te_all[idx_c].to(device=dev, dtype=torch.float32, non_blocking=True)
        else:
            tf, te = target_bank(t_imgs, border)
        tf = tf.reshape(B, K, *tf.shape[1:])
        te = te.reshape(B, K, *te.shape[1:])
        wmean = (cand_w[:, :, None, None] * t_imgs.reshape(B, K, 64, 64)).sum(1)
        norm_wmean = wmean / wmean.amax(dim=(1, 2), keepdim=True).clamp_min(1e-3)
        if cfg.get("gray_init", "norm_wmean") == "top1_blend":
            init = 0.5 * glyph_t[crisp_idx] + 0.5 * norm_wmean
        else:
            init = norm_wmean
        logits = torch.logit(init.clamp(0.03, 0.97))
    logits = logits.detach().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=float(cfg["gray_lr"]))
    for step in range(n_steps):
        x = torch.sigmoid(logits)
        s = expected_contour_scores(x, tf, te, border, step >= shift_from)
        loss = -(cand_w * s).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        gray_u8 = (torch.sigmoid(logits) * 255.0).round().clamp(0, 255).to(torch.uint8)
        x_q = gray_u8.float() / 255.0
        e_gray = (cand_w * expected_contour_scores(x_q, tf, te, border, True)).sum(1)
        e_crisp = (cand_w * expected_contour_scores(glyph_t[crisp_idx], tf, te, border, True)).sum(1)
    return gray_u8, e_gray, e_crisp


# --------------------------------------------------------------------------------------
# 3. Per-block gray upgrade with OOM-safe batching & resume caching
# --------------------------------------------------------------------------------------
def _cache_signature(cfg: dict, use_gray: bool, smoke_rows):
    return {
        "beta": float(cfg["beta"]),
        "sinkhorn_iters": int(cfg["sinkhorn_iters"]),
        "conf_thresh": float(cfg["conf_thresh"]),
        "top_k": int(cfg["top_k"]),
        "gray_steps": int(cfg["gray_steps"]),
        "gray_shift_steps": int(cfg["gray_shift_steps"]),
        "gray_lr": float(cfg["gray_lr"]),
        "gray_border": int(cfg["gray_border"]),
        "gate_margin": float(cfg["gate_margin"]),
        "gray_init": str(cfg.get("gray_init", "norm_wmean")),
        "use_gray": bool(use_gray),
        "smoke_rows": None if smoke_rows is None else int(smoke_rows),
    }


def process_v5_block(npz_path: Path, glyph_u8: np.ndarray, glyph_t: torch.Tensor,
                     cfg: dict, device: torch.device, gray_batch: int,
                     cache_path: Path, label: str, use_gray: bool = True,
                     smoke_rows=None, target_cache=None, resume: bool = True,
                     verbose: bool = True):
    """Upgrade one v5.4 block (.npz with sids, sim, sel) using gated Gray Expected-OCF."""
    sig = _cache_signature(cfg, use_gray, smoke_rows)
    if resume and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as c:
                meta = json.loads(str(c["meta_json"]))
                if meta.get("sig") == sig:
                    sids = [str(s) for s in c["sids"]]
                    pred_u8 = c["pred_u8"]
                    if verbose:
                        print(
                            f"  [RESUME {label}] gray={meta['n_gray']}/{meta['n_opt']} "
                            f"(+{meta['mean_gray_gain']:.2f} surr) | cached ({meta['sec']:.1f}s)",
                            flush=True,
                        )
                    meta["resumed"] = True
                    return sids, pred_u8, meta
        except Exception as exc:
            if verbose:
                print(f"  [WARN {label}] ignoring unreadable cache {cache_path.name}: {exc}", flush=True)

    t0 = time.time()
    with np.load(npz_path, allow_pickle=False) as d:
        sids = [str(s) for s in d["sids"]]
        sim = np.asarray(d["sim"], dtype=np.float32)
        sel_np = np.asarray(d["sel"], dtype=np.int64)

    N, C = sim.shape
    assert len(sids) == N and len(sel_np) == N, f"{label}: shape mismatch ({len(sids)}, {sim.shape}, {sel_np.shape})"
    assert C == len(glyph_u8), f"{label}: expected {len(glyph_u8)} glyph cols, got {C}"

    P = sinkhorn_posteriors(zrow(sim), temperature=1.0 / float(cfg["beta"]),
                            n_iter=int(cfg["sinkhorn_iters"]), device=device)
    p1 = P.max(dim=1).values
    sel_t = torch.as_tensor(sel_np, dtype=torch.long, device=device)
    pred_u8 = glyph_u8[sel_np].copy()

    n_opt = n_gray = 0
    sum_gain_gray = 0.0
    if use_gray:
        unc = torch.nonzero(p1 < float(cfg["conf_thresh"])).flatten()
        if smoke_rows is not None and int(smoke_rows) >= 0:
            unc = unc[:int(smoke_rows)]
        n_opt = int(len(unc))
        K = int(min(cfg["top_k"], C))
        margin = float(cfg["gate_margin"])
        bs = max(1, int(gray_batch))
        pos = 0
        while pos < n_opt:
            rows = unc[pos:pos + bs]
            try:
                w, idx = torch.topk(P[rows], K, dim=1)
                w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
                g_u8, e_g, e_c = optimize_gray_images(
                    idx, w, glyph_t, sel_t[rows], cfg, target_cache=target_cache
                )
            except torch.cuda.OutOfMemoryError:
                if device.type != "cuda" or bs <= 4:
                    raise
                bs = max(4, bs // 2)
                clear_device_cache(device)
                if verbose:
                    print(f"    [{label}] CUDA OOM -> backing off gray_batch to {bs}", flush=True)
                continue
            use = (e_g > (e_c + margin)) & (g_u8.amax(dim=(1, 2)) > 0)
            if bool(use.any()):
                rows_cpu = rows[use].cpu().numpy()
                pred_u8[rows_cpu] = g_u8[use].cpu().numpy()
                n_gray += int(use.sum().item())
                sum_gain_gray += float((e_g - e_c)[use].sum().item())
            pos += len(rows)

    sec = time.time() - t0
    meta = {
        "block": label, "n": int(N), "mean_p1": float(p1.mean().item()),
        "frac_conf": float((p1 >= float(cfg["conf_thresh"])).float().mean().item()),
        "unique_sel": int(len(np.unique(sel_np))),
        "n_opt": int(n_opt), "n_gray": int(n_gray),
        "mean_gray_gain": (sum_gain_gray / max(n_gray, 1)) * 100.0,
        "mean_block_gain": (sum_gain_gray / max(N, 1)) * 100.0,
        "sec": float(sec), "resumed": False, "sig": sig,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_path, sids=np.array(sids), pred_u8=pred_u8,
        sel=sel_np.astype(np.int32), meta_json=np.array(json.dumps(meta)),
    )
    tmp_path.replace(cache_path)
    clear_device_cache(device)
    if verbose:
        print(
            f"  [{label}] mean_p1={meta['mean_p1']:.3f} conf={meta['frac_conf']:.1%} "
            f"gray={n_gray}/{n_opt} (+{meta['mean_gray_gain']:.2f} surr on gray, "
            f"+{meta['mean_block_gain']:.2f} block) | {sec:.1f}s",
            flush=True,
        )
    return sids, pred_u8, meta


# --------------------------------------------------------------------------------------
# 4. Task 1 loading, packaging (submission.zip + kaggle_submission.zip), verification
# --------------------------------------------------------------------------------------
def load_verified_task1_rows(task1_zip: Path):
    """Read all 2,720 Task 1 rows verbatim from an existing submission zip and verify
    every PNG is 64x64 mode='L' binary {0, 255} with 0 blanks.
    Returns (t1_b64_map, t1_bytes_map, t1_u8_map)."""
    t1_b64, t1_bytes, t1_u8 = {}, {}, {}
    with zipfile.ZipFile(task1_zip, "r") as z:
        assert "submission.csv" in z.namelist(), f"{task1_zip} missing submission.csv"
        with z.open("submission.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
            header = next(reader)
            assert header == ["sample_id", "prediction"], f"Unexpected header: {header}"
            for sid, b64 in reader:
                if sid.startswith("test_task1_"):
                    raw_b = base64.b64decode(b64)
                    im = Image.open(io.BytesIO(raw_b))
                    assert im.format == "PNG" and im.mode == "L" and im.size == GLYPH_SIZE, (
                        f"Task 1 {sid}: bad image ({im.format}, {im.mode}, {im.size})"
                    )
                    arr = np.asarray(im, dtype=np.uint8)
                    assert bool(np.all((arr == 0) | (arr == 255))), (
                        f"Task 1 {sid}: must be binary {{0, 255}}"
                    )
                    assert arr.max() > 0, f"Task 1 {sid}: blank (all-zero) prediction"
                    t1_b64[sid] = b64
                    t1_bytes[sid] = raw_b
                    t1_u8[sid] = arr
    expected = {f"test_task1_pic{i}" for i in range(EXPECTED_COUNTS["task1"])}
    assert set(t1_b64.keys()) == expected, (
        f"Task 1 ID mismatch: got {len(t1_b64)}, expected {EXPECTED_COUNTS['task1']}"
    )
    return t1_b64, t1_bytes, t1_u8


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    b = buf.getvalue()
    if len(b) > 65536:
        raise ValueError(f"PNG exceeds 64 KB limit ({len(b)} bytes)")
    return b


def write_submissions(t1_b64: dict, t1_bytes: dict, preds_t2: dict, preds_t3: dict,
                      out_dir: Path, png_zip_name: str = "submission.zip",
                      kaggle_zip_name: str = "kaggle_submission.zip"):
    """Write validated 30,200-image submission.zip (ZIP_STORED) and kaggle_submission.zip."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for task, d in (("task2", preds_t2), ("task3", preds_t3)):
        exp_n = EXPECTED_COUNTS[task]
        exp_ids = {f"test_{task}_pic{i}" for i in range(exp_n)}
        assert set(d.keys()) == exp_ids, f"[{task}] ID mismatch: got {len(d)}, expected {exp_n}"
        for sid, arr in d.items():
            if arr.shape != GLYPH_SIZE or arr.dtype != np.uint8:
                raise ValueError(f"{sid}: expected (64,64) uint8, got {arr.shape} {arr.dtype}")
            if arr.max() == 0:
                raise ValueError(f"{sid}: blank prediction")

    sub_zip = out_dir / png_zip_name
    kaggle_zip = out_dir / kaggle_zip_name
    cache = {}
    with zipfile.ZipFile(sub_zip, "w", compression=zipfile.ZIP_STORED) as z_png, \
         zipfile.ZipFile(kaggle_zip, "w", compression=zipfile.ZIP_DEFLATED) as z_kag:
        with z_kag.open("submission.csv", "w") as raw_csv, \
             io.TextIOWrapper(raw_csv, encoding="utf-8", newline="") as dest:
            writer = csv.writer(dest)
            writer.writerow(["sample_id", "prediction"])
            for i in range(EXPECTED_COUNTS["task1"]):
                sid = f"test_task1_pic{i}"
                z_png.writestr(f"task1/{sid}.png", t1_bytes[sid])
                writer.writerow([sid, t1_b64[sid]])
            for task, d in (("task2", preds_t2), ("task3", preds_t3)):
                for i in range(EXPECTED_COUNTS[task]):
                    sid = f"test_{task}_pic{i}"
                    arr = d[sid]
                    key = arr.tobytes()
                    if key not in cache:
                        b = _png_bytes(arr)
                        cache[key] = (b, base64.b64encode(b).decode("ascii"))
                    b, b64 = cache[key]
                    z_png.writestr(f"{task}/{sid}.png", b)
                    writer.writerow([sid, b64])
    print(
        f"\n[Packaging] Wrote {sub_zip.name} ({sub_zip.stat().st_size / 1e6:.2f} MB) and "
        f"{kaggle_zip.name} ({kaggle_zip.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )
    return sub_zip, kaggle_zip


def save_prediction_preview(t1_u8: dict, preds_t2: dict, preds_t3: dict,
                            out_dir: Path, n_cols: int = 12,
                            name: str = "preview_v5_gray.png") -> Path:
    """Save a 3x12 visual preview grid (Row 0: Task 1, Row 1: Task 2, Row 2: Task 3)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad, cell = 4, 68
    rows_data = [("task1", t1_u8), ("task2", preds_t2), ("task3", preds_t3)]
    canvas = np.full((len(rows_data) * cell + pad, n_cols * cell + pad), 40, dtype=np.uint8)
    for r, (task, d) in enumerate(rows_data):
        for c in range(n_cols):
            arr = d.get(f"test_{task}_pic{c}")
            if arr is not None:
                canvas[pad + r * cell:pad + r * cell + 64, pad + c * cell:pad + c * cell + 64] = arr
    path = out_dir / name
    Image.fromarray(canvas, mode="L").save(path)
    return path


def verify_kaggle_zip(kaggle_zip: Path, png_zip: Path = None):
    """Strict 30,200-row verification: Task 1 binary {0,255}, Tasks 2/3 valid mode='L' 64x64,
    0 blanks, exact row ordering, and optional submission.zip 30,200-entry check."""
    order = [(task, f"test_{task}_pic{i}") for task, n in EXPECTED_COUNTS.items() for i in range(n)]
    counts = {t: dict(rows=0, gray=0, blank=0) for t in EXPECTED_COUNTS}
    with zipfile.ZipFile(kaggle_zip, "r") as z:
        assert z.namelist() == ["submission.csv"], f"Unexpected entries: {z.namelist()}"
        with z.open("submission.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
            assert next(reader) == ["sample_id", "prediction"], "bad header"
            rows = list(reader)
    assert len(rows) == 30200, f"Expected 30200 rows, got {len(rows)}"
    decoded = {}
    for (task, sid_exp), (sid, b64) in zip(order, rows):
        assert sid == sid_exp, f"row order mismatch: {sid} != {sid_exp}"
        if b64 not in decoded:
            im = Image.open(io.BytesIO(base64.b64decode(b64)))
            assert im.format == "PNG" and im.mode == "L" and im.size == GLYPH_SIZE, sid
            arr = np.asarray(im, dtype=np.uint8)
            decoded[b64] = (bool(np.all((arr == 0) | (arr == 255))), arr.max() == 0)
        is_bin, is_blank = decoded[b64]
        if task == "task1":
            assert is_bin, f"Task 1 PNG must be binary {{0, 255}}: {sid}"
        assert not is_blank, f"Blank prediction found: {sid}"
        counts[task]["rows"] += 1
        counts[task]["gray"] += int(not is_bin)
        counts[task]["blank"] += int(is_blank)
    for t, c in counts.items():
        assert c["rows"] == EXPECTED_COUNTS[t], (t, c)
    if png_zip is not None:
        with zipfile.ZipFile(png_zip, "r") as z:
            names = z.namelist()
            assert len(names) == 30200, f"{png_zip} expected 30200 PNGs, got {len(names)}"
    print(
        f"[VERIFIED] {kaggle_zip}: 30,200 rows | "
        + " | ".join(
            f"{t}: {c['rows']} rows, {c['gray']} gray, {c['blank']} blank"
            for t, c in counts.items()
        ),
        flush=True,
    )
    return counts


def print_summary_table(metas: list, total_sec: float):
    print("\n" + "=" * 92)
    print(f"{'Block':<22} {'N':>6} {'p1':>6} {'Opt':>6} {'Gray':>6} {'+Surr(G)':>9} {'+Surr(B)':>9} {'Time(s)':>8} {'Src':>6}")
    print("-" * 92)
    tot_n = tot_opt = tot_gray = 0
    for m in metas:
        tot_n += m["n"]
        tot_opt += m["n_opt"]
        tot_gray += m["n_gray"]
        src = "cache" if m.get("resumed") else "run"
        print(
            f"{m['block']:<22} {m['n']:>6d} {m['mean_p1']:>6.3f} {m['n_opt']:>6d} {m['n_gray']:>6d} "
            f"{m['mean_gray_gain']:>+9.2f} {m['mean_block_gain']:>+9.2f} {m['sec']:>8.1f} {src:>6}"
        )
    print("-" * 92)
    print(f"{'TOTAL (T2+T3)':<22} {tot_n:>6d} {'':>6} {tot_opt:>6d} {tot_gray:>6d} {'':>9} {'':>9} {total_sec:>8.1f}")
    print("=" * 92, flush=True)


# --------------------------------------------------------------------------------------
# 5. End-to-end runner & CLI
# --------------------------------------------------------------------------------------
def run_merge(data_dir, v5_dir, task1_zip, out_dir, *,
              smoke_rows=None, no_gray: bool = False, skip_t2_m1_gray: bool = False,
              device_arg: str = "auto", gray_batch: int = 0, gate_margin: float = None,
              block_cfgs: dict = None, resume: bool = True):
    t_start = time.time()
    data_dir = Path(data_dir)
    v5_dir = Path(v5_dir)
    task1_zip = Path(task1_zip)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "block_cache"

    device = resolve_device(device_arg)
    bs = select_gray_batch(device, override=gray_batch)
    vram_str = (
        f"{torch.cuda.get_device_name(device)} ({torch.cuda.get_device_properties(device).total_memory / 1024**3:.1f} GB)"
        if device.type == "cuda" else "CPU"
    )
    print(
        f"=== v5.4 + Upgraded Gray Expected-OCF Merger | {vram_str} | gray_batch={bs} "
        f"| no_gray={no_gray} | skip_t2_m1_gray={skip_t2_m1_gray} | smoke_rows={smoke_rows} ===",
        flush=True,
    )

    with np.load(data_dir / "train" / "pictures.npz", allow_pickle=False) as f:
        raw_u8 = f["images"]
    glyph_f32 = (raw_u8 >= 128).astype(np.float32)
    glyph_u8 = (glyph_f32 * 255.0).astype(np.uint8)
    glyph_t = torch.as_tensor(glyph_f32, dtype=torch.float32, device=device)
    print(f"[Glyphs] Loaded {len(glyph_u8)} binary glyphs from {data_dir / 'train' / 'pictures.npz'}", flush=True)

    t1_b64, t1_bytes, t1_u8 = load_verified_task1_rows(task1_zip)
    print(f"[Task 1] Verified {len(t1_b64)} binary {{0,255}} rows from {task1_zip}", flush=True)

    cfgs = {k: dict(v) for k, v in DEFAULT_BLOCK_CFGS.items()}
    if block_cfgs:
        for k, v in block_cfgs.items():
            cfgs[k].update(v)
    if gate_margin is not None:
        for k in cfgs:
            cfgs[k]["gate_margin"] = float(gate_margin)

    target_cache = None
    if not no_gray:
        t_bank = time.time()
        target_cache = precompute_target_bank(
            glyph_f32, border=int(cfgs["task3"]["gray_border"]),
            device=device, store_device="cpu", batch=256,
        )
        mb = (target_cache[0].numel() * target_cache[0].element_size() +
              target_cache[1].numel() * target_cache[1].element_size()) / 1e6
        print(
            f"[TargetBank] Precomputed {len(glyph_f32)} glyphs on CPU "
            f"({target_cache[0].dtype}, {mb:.0f} MB RAM, {time.time() - t_bank:.1f}s)",
            flush=True,
        )

    preds_t2, preds_t3, metas = {}, {}, []
    for m in MICE:
        use_g = (not no_gray) and not (skip_t2_m1_gray and m == "mice1")
        sids, pred_u8, meta = process_v5_block(
            npz_path=v5_dir / f"sim_t2_s5_{m}.npz",
            glyph_u8=glyph_u8, glyph_t=glyph_t, cfg=cfgs[f"task2_{m}"],
            device=device, gray_batch=bs,
            cache_path=cache_dir / f"task2_{m}_session5.npz",
            label=f"task2_{m}_s5", use_gray=use_g, smoke_rows=smoke_rows,
            target_cache=target_cache, resume=resume,
        )
        metas.append(meta)
        for sid, arr in zip(sids, pred_u8):
            preds_t2[sid] = arr

    for m in MICE:
        for sess in SESSIONS:
            sids, pred_u8, meta = process_v5_block(
                npz_path=v5_dir / f"sim_t3_{m}_{sess}.npz",
                glyph_u8=glyph_u8, glyph_t=glyph_t, cfg=cfgs["task3"],
                device=device, gray_batch=bs,
                cache_path=cache_dir / f"task3_{m}_{sess}.npz",
                label=f"task3_{m}_{sess}", use_gray=(not no_gray),
                smoke_rows=smoke_rows, target_cache=target_cache, resume=resume,
            )
            metas.append(meta)
            for sid, arr in zip(sids, pred_u8):
                preds_t3[sid] = arr

    total_sec = time.time() - t_start
    print_summary_table(metas, total_sec)
    sub_zip, kaggle_zip = write_submissions(t1_b64, t1_bytes, preds_t2, preds_t3, out_dir)
    preview_path = save_prediction_preview(t1_u8, preds_t2, preds_t3, out_dir)
    print(f"[Preview] Saved 3x12 visual grid to {preview_path}", flush=True)
    counts = verify_kaggle_zip(kaggle_zip, png_zip=sub_zip)
    return {
        "submission_zip": str(sub_zip), "kaggle_zip": str(kaggle_zip),
        "preview_png": str(preview_path), "counts": counts,
        "metas": metas, "total_sec": total_sec,
    }


def _parse_args():
    ap = argparse.ArgumentParser(description="Merge v5.4 Task 2/3 with Upgraded Gray Expected-OCF + Task 1 zip.")
    ap.add_argument("--data", type=str, required=True, help="Dataset dir containing train/pictures.npz")
    ap.add_argument("--v5-dir", type=str, required=True, help="Dir containing sim_t2_s5_*.npz & sim_t3_*.npz")
    ap.add_argument("--task1-zip", type=str, required=True, help="Existing zip with verified 2,720 Task 1 rows")
    ap.add_argument("--out", type=str, required=True, help="Output dir for zips, preview, and block_cache")
    ap.add_argument("--smoke-rows", type=int, default=None, help="Optional cap on gray-optimized rows per block")
    ap.add_argument("--no-gray", action="store_true", help="Disable gray optimization (pure v5.4 crisp sel)")
    ap.add_argument("--skip-t2-m1-gray", action="store_true", help="Skip gray optimization on Task 2 mice1")
    ap.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda:0")
    ap.add_argument("--gray-batch", type=int, default=0, help="Override auto VRAM-safe batch size")
    ap.add_argument("--gate-margin", type=float, default=None, help="Override gate_margin (default 0.005)")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing block_cache/*.npz")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_merge(
        data_dir=args.data, v5_dir=args.v5_dir, task1_zip=args.task1_zip, out_dir=args.out,
        smoke_rows=args.smoke_rows, no_gray=args.no_gray, skip_t2_m1_gray=args.skip_t2_m1_gray,
        device_arg=args.device, gray_batch=args.gray_batch, gate_margin=args.gate_margin,
        resume=not args.no_resume,
    )
