"""Task 1 decoding core: exact SourceHanSansSC v2.005 renderer, 340-char dict,
fast GPU pairwise OCF, Sinkhorn+MBR, mice2 cross-session EB, and self-training.

Plain, inline-able Python (numpy/scipy/torch/PIL + optional fontTools; no local imports).
"""
from functools import lru_cache
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

SOURCE_HAN_V2005_ZIP_URL = (
    "https://github.com/adobe-fonts/source-han-sans/releases/download/"
    "2.005R/09_SourceHanSansSC.zip"
)
SOURCE_HAN_FALLBACK_OTF_URL = (
    "https://github.com/adobe-fonts/source-han-sans/raw/release/"
    "OTF/SimplifiedChinese/SourceHanSansSC-Regular.otf"
)
UNIHAN_URL = "https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip"
TGH_L1_MAX_STROKE13_COUNT = 3048
RARE_40_TASK1_CHARS = list(
    "叿妅屾吢坔吅圸忎岄沝奀沯旵呇圼炏圭弜吙夼"
    "砳孖圲汖昍杳㺭斦旲旻牪杲玨杄屸灴夶坓砇杕"
)


def _check_font_revision(font_path: Path, expected_rev: float = 2.005):
    """Inspect OTF head.fontRevision via optional fontTools; warn if != expected_rev."""
    try:
        from fontTools.ttLib import TTFont
        with TTFont(str(font_path), lazy=True) as tt:
            rev = float(tt["head"].fontRevision)
        if abs(rev - expected_rev) > 1e-3:
            print(
                f"[Warning] {font_path.name} fontRevision={rev:.3f} != {expected_rev:.3f}",
                flush=True,
            )
        return rev
    except Exception:
        return None


def ensure_source_han_font(cache_dir, local_path=None) -> Path:
    """Return cached SourceHanSansSC-Regular.otf (v2.005), downloading if needed."""
    if local_path is not None:
        lp = Path(local_path)
        if lp.exists() and lp.stat().st_size > 0:
            _check_font_revision(lp)
            return lp
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / "SourceHanSansSC-Regular.otf"
    if not dst.exists() or dst.stat().st_size == 0:
        tmp_zip = cache_dir / "_tmp_SourceHanSansSC_2.005R.zip"
        try:
            print(f"[Font] Downloading v2.005R zip -> {dst}", flush=True)
            urllib.request.urlretrieve(SOURCE_HAN_V2005_ZIP_URL, tmp_zip)
            with zipfile.ZipFile(tmp_zip) as zf:
                matches = [
                    m for m in zf.namelist()
                    if m.endswith("SourceHanSansSC-Regular.otf") and not m.startswith("__MACOSX")
                ]
                if not matches:
                    raise RuntimeError("SourceHanSansSC-Regular.otf not found in zip")
                with zf.open(matches[0]) as src_f, open(dst, "wb") as out_f:
                    out_f.write(src_f.read())
        except Exception as exc:
            print(f"[Font] v2.005R zip failed ({exc}); trying fallback OTF URL", flush=True)
            urllib.request.urlretrieve(SOURCE_HAN_FALLBACK_OTF_URL, dst)
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
    _check_font_revision(dst)
    return dst


def render_glyph_exact(
    ch: str, font: ImageFont.FreeTypeFont, canvas_sz: int = 2000, mid_sz: int = 500, out_sz: int = 64
):
    """Render glyph: font_size=1600 on 2000x2000 'L', floor bbox-center, LANCZOS 2000->500->64, >=128."""
    im = Image.new("L", (canvas_sz, canvas_sz), 0)
    ImageDraw.Draw(im).text((canvas_sz // 2, canvas_sz // 2), ch, fill=255, font=font, anchor="mm")
    bb = im.getbbox()
    if bb is None:
        return np.zeros((out_sz, out_sz), dtype=np.uint8), True
    g = im.crop(bb)
    c = Image.new("L", (canvas_sz, canvas_sz), 0)
    c.paste(g, ((canvas_sz - g.size[0]) // 2, (canvas_sz - g.size[1]) // 2))
    im_mid = c.resize((mid_sz, mid_sz), Image.Resampling.LANCZOS)
    im_out = im_mid.resize((out_sz, out_sz), Image.Resampling.LANCZOS)
    arr = (np.asarray(im_out, dtype=np.uint8) >= 128).astype(np.uint8) * 255
    return arr, False


def render_glyphs_exact(chars, font_path, font_size: int = 1600):
    """Render a list of characters with the exact v2.005 pipeline -> (N,64,64) uint8 {0,255}."""
    font = ImageFont.truetype(str(font_path), font_size)
    out = np.zeros((len(chars), 64, 64), dtype=np.uint8)
    empty = []
    for i, ch in enumerate(chars):
        arr, is_empty = render_glyph_exact(ch, font)
        out[i] = arr
        if is_empty:
            empty.append(ch)
    return out, empty


def validate_renderer_against_train(train_u8: np.ndarray, chars, font_path, sample_indices=None):
    """Compare rendered glyphs against train/pictures.npz ground-truth binaries."""
    idx = np.arange(len(chars)) if sample_indices is None else np.asarray(sample_indices)
    sub_chars = [chars[int(i)] for i in idx]
    ren_u8, empty = render_glyphs_exact(sub_chars, font_path)
    gt = (np.asarray(train_u8[idx]) >= 128)
    pr = (ren_u8 >= 128)
    inter = (gt & pr).sum(axis=(1, 2)).astype(np.float64)
    union = np.maximum((gt | pr).sum(axis=(1, 2)), 1).astype(np.float64)
    exact_px = (gt == pr).mean(axis=(1, 2))
    return {
        "n": int(len(idx)),
        "empty": empty,
        "mean_iou": float((inter / union).mean()),
        "min_iou": float((inter / union).min()),
        "mean_exact_px": float(exact_px.mean()),
        "exact_100pct": int((exact_px == 1.0).sum()),
    }


def _download_cached(url: str, dst: Path, label: str) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size == 0:
        print(f"[Cache] Downloading {label} -> {dst}", flush=True)
        urllib.request.urlretrieve(url, dst)
    return dst


def _standardize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _load_tgh_l1_chars(unihan_zip_path: Path) -> list:
    tgh_list = []
    with zipfile.ZipFile(unihan_zip_path) as zf:
        txt = zf.read("Unihan_OtherMappings.txt").decode("utf-8", errors="ignore")
    for line in txt.splitlines():
        if "\tkTGH\t" in line:
            cp, _, val = line.split("\t")
            for part in val.split():
                if part.startswith("2013:"):
                    idx = int(part.split(":")[1])
                    if 1 <= idx <= TGH_L1_MAX_STROKE13_COUNT:
                        tgh_list.append((idx, chr(int(cp[2:], 16))))
    tgh_list.sort(key=lambda pair: pair[0])
    chars = [ch for _, ch in tgh_list]
    if len(chars) != TGH_L1_MAX_STROKE13_COUNT:
        raise RuntimeError(
            f"Expected {TGH_L1_MAX_STROKE13_COUNT} TGH-2013 L1 chars, got {len(chars)}"
        )
    return chars


def build_task1_dictionary(
    train_raw_u8: np.ndarray,
    cache_dir,
    local_font_path=None,
    force_rebuild: bool = False,
):
    """Build (and cache) the exact 340-char Task 1 dictionary:
    300 unseen TGH-2013 L1 (1..3048) via 1-to-1 Hungarian vs train/pictures.npz + RARE_40_TASK1_CHARS.

    Returns:
        novel_bin_f32: (340, 64, 64) float32 in {0.0, 1.0}
        novel_u8:      (340, 64, 64) uint8 in {0, 255}
        novel_chars:   list[str] of length 340
        diag:          dict with match stats, font_path, matched_train_chars
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "task1_dict_340_v2005.npz"
    if cache_path.exists() and not force_rebuild:
        with np.load(cache_path, allow_pickle=False) as z:
            novel_u8 = z["novel_u8"].astype(np.uint8)
            novel_chars = z["novel_chars"].tolist()
            matched_train_chars = z["matched_train_chars"].tolist()
            font_path_cached = (
                str(z["font_path"].item()) if "font_path" in z.files
                else str(local_font_path or (cache_dir / "SourceHanSansSC-Regular.otf"))
            )
            diag = {
                "cached": True,
                "font_path": font_path_cached,
                "matched_r_mean": float(z["matched_r_mean"]),
                "matched_r_min": float(z["matched_r_min"]),
                "matched_train_chars": matched_train_chars,
            }
        return (novel_u8 >= 128).astype(np.float32), novel_u8, novel_chars, diag

    font_path = ensure_source_han_font(cache_dir, local_path=local_font_path)
    unihan_path = _download_cached(UNIHAN_URL, cache_dir / "Unihan.zip", "Unihan.zip")
    tgh_chars = _load_tgh_l1_chars(unihan_path)

    glyphs_u8, empty_l1 = render_glyphs_exact(tgh_chars, font_path)
    if empty_l1:
        print(f"[Warning] {len(empty_l1)} empty L1 glyphs: {empty_l1[:10]}", flush=True)

    tpls_p = _standardize_rows(glyphs_u8.reshape(len(glyphs_u8), -1))
    tr_p = _standardize_rows(np.asarray(train_raw_u8).reshape(len(train_raw_u8), -1))
    sim = tr_p @ tpls_p.T
    row_ind, col_ind = linear_sum_assignment(-sim)
    matched_r = sim[row_ind, col_ind]

    matched_train_chars = [""] * len(train_raw_u8)
    for r, c in zip(row_ind, col_ind):
        matched_train_chars[int(r)] = tgh_chars[int(c)]

    is_seen = np.zeros(TGH_L1_MAX_STROKE13_COUNT, dtype=bool)
    is_seen[col_ind] = True
    unseen_idx = np.flatnonzero(~is_seen)
    unseen_chars = [tgh_chars[i] for i in unseen_idx]
    unseen_u8 = glyphs_u8[unseen_idx]

    if len(RARE_40_TASK1_CHARS) != 40 or len(set(RARE_40_TASK1_CHARS)) != 40:
        raise RuntimeError("RARE_40_TASK1_CHARS must contain 40 unique characters")
    rare40_u8, empty_r40 = render_glyphs_exact(RARE_40_TASK1_CHARS, font_path)
    if empty_r40:
        print(f"[Warning] Empty rare-40 glyphs: {empty_r40}", flush=True)

    novel_u8 = np.concatenate([unseen_u8, rare40_u8], axis=0).astype(np.uint8)
    novel_chars = unseen_chars + RARE_40_TASK1_CHARS
    np.savez_compressed(
        cache_path,
        novel_u8=novel_u8,
        novel_chars=np.asarray(novel_chars),
        matched_train_chars=np.asarray(matched_train_chars),
        matched_r_mean=np.float32(matched_r.mean()),
        matched_r_min=np.float32(matched_r.min()),
        font_path=np.asarray(str(font_path)),
    )
    diag = {
        "cached": False,
        "font_path": str(font_path),
        "matched_r_mean": float(matched_r.mean()),
        "matched_r_min": float(matched_r.min()),
        "matched_train_chars": matched_train_chars,
    }
    return (novel_u8 >= 128).astype(np.float32), novel_u8, novel_chars, diag


@lru_cache(maxsize=16)
def _ocf_operators(size: int, device_str: str):
    """Separable Gaussian 0th/1st/2nd derivative matrices for scales (1, 2, 4) + pool sigma=2."""
    r = torch.arange(size, dtype=torch.float64)
    d = r[:, None] - r[None, :]
    ops = []
    for s in (1, 2, 4):
        g = (-0.5 * (d / s).square()).exp() * (d.abs() <= 4 * s)
        g = g / g[size // 2].sum().clone()
        ops.extend([g, -d * g / (s ** 2), (d.square() / (s ** 4) - 1.0 / (s ** 2)) * g])
    x = torch.stack(ops).to(device=torch.device(device_str), dtype=torch.float32)
    y = x[[2, 1, 0, 5, 4, 3, 8, 7, 6]]
    return x.transpose(-1, -2).contiguous(), y, x[3]


def _ocf_fields_and_energy(imgs_bin: torch.Tensor, border: int):
    """Precompute directional fields (C,3,4,H,W) and pooled energy (C,3,H,W) for all glyphs."""
    x = F.pad(imgs_bin.float(), (border,) * 4)
    horiz, vert, g = _ocf_operators(x.size(-1), str(x.device))
    hess = vert @ (x @ horiz)  # (C, 9, H, W)
    yy, xy, xx = hess.reshape(len(x), 3, 3, *x.shape[-2:]).unbind(2)
    avg = 0.5 * (xx + yy)
    fields = torch.stack([xx, avg + xy, yy, avg - xy], dim=2)  # (C, 3, 4, H, W)
    energy = (g @ fields.square().sum(2) @ g).clamp_min(0.0)  # (C, 3, H, W)
    return fields, energy, g


@torch.inference_mode()
def compute_pairwise_ocf_matrix(
    imgs_bin: np.ndarray,
    device=None,
    border: int = 8,
    shifts: bool = True,
    chunk_size: int = 64,
    cache_path=None,
) -> np.ndarray:
    """Compute exact (C, C) pairwise OCF matrix in [0, 100] (pred=row j, target=col i).

    Matches sec24_contour.py / official unregistered directional-energy OCF (border=8 or 32,
    shifts=True). Caches to disk when cache_path is provided.
    """
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists() and cp.stat().st_size > 0:
            mat = np.load(cp)
            if mat.shape == (len(imgs_bin), len(imgs_bin)):
                return mat.astype(np.float32)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    arr = (np.asarray(imgs_bin) >= 0.5).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    c_num = arr.shape[0]
    t_imgs = torch.as_tensor(arr, device=device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, enabled=False):
        fields, energy, g = _ocf_fields_and_energy(t_imgs, border)
        h = fields.shape[-1]
        wide_f = F.pad(fields, (1,) * 4) if shifts else fields
        wide_e = F.pad(energy, (1,) * 4) if shifts else energy
        offsets = [(dy, dx) for dy in range(3) for dx in range(3)] if shifts else [(0, 0)]

        out = np.zeros((c_num, c_num), dtype=np.float32)
        for j in range(c_num):
            pj = fields[j : j + 1]  # (1, 3, 4, H, W)
            aj = energy[j : j + 1]  # (1, 3, H, W)
            for i0 in range(0, c_num, chunk_size):
                i1 = min(i0 + chunk_size, c_num)
                bi = energy[i0:i1]
                agree = torch.zeros_like(bi)
                for dy, dx in offsets:
                    sh_t = wide_f[i0:i1, ..., dy : dy + h, dx : dx + h]
                    sh_b = wide_e[i0:i1, ..., dy : dy + h, dx : dx + h]
                    cross = g @ (pj * sh_t).sum(2) @ g
                    cos2 = cross.relu().square() / (aj * sh_b).clamp_min(1e-18)
                    agree = torch.maximum(agree, cos2.clamp_max(1.0))
                shared = (torch.minimum(aj, bi) * agree).sum((1, 2, 3))
                union = (aj + bi).sum((1, 2, 3)) - shared
                sc = torch.where(union > 0, 100.0 * shared / union.clamp_min(1e-12), torch.full_like(union, 100.0))
                out[j, i0:i1] = sc.cpu().numpy()
        np.fill_diagonal(out, 100.0)

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.save(cp, out)
    return out


def sinkhorn_square(log_scores: np.ndarray, T: float = 1.5, n_iters: int = 60) -> np.ndarray:
    """Log-domain square Sinkhorn scaling at temperature T -> doubly-stochastic posterior P (N,N)."""
    m = np.asarray(log_scores, dtype=np.float64) / float(T)
    for _ in range(n_iters):
        m = m - (np.max(m, axis=1, keepdims=True) + np.log(np.sum(np.exp(m - np.max(m, axis=1, keepdims=True)), axis=1, keepdims=True)))
        m = m - (np.max(m, axis=0, keepdims=True) + np.log(np.sum(np.exp(m - np.max(m, axis=0, keepdims=True)), axis=0, keepdims=True)))
    p = np.exp(m - np.max(m, axis=1, keepdims=True))
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


def mbr_decode(P: np.ndarray, ocf_mat: np.ndarray, compute_hungarian: bool = False) -> dict:
    """Minimum Bayes Risk decode: argmax_j sum_i P[r, i] * OCF(j, i) where ocf_mat[j, i] = OCF(j, i)."""
    p = np.asarray(P, dtype=np.float64)
    ocf = np.asarray(ocf_mat, dtype=np.float64)
    expected = p @ ocf.T  # (N, C): E[r, j] = sum_i P[r, i] * ocf[j, i]
    pred_idx = expected.argmax(axis=1).astype(np.int64)
    exp_ocf = expected[np.arange(len(p)), pred_idx]
    res = {
        "pred_idx": pred_idx,
        "expected_ocf": exp_ocf.astype(np.float32),
        "mean_expected_ocf": float(exp_ocf.mean()),
        "unique_preds": int(len(np.unique(pred_idx))),
        "mean_max_prob": float(p.max(axis=1).mean()),
    }
    if compute_hungarian:
        _, hung_idx = linear_sum_assignment(-expected)
        hung_ocf = expected[np.arange(len(p)), hung_idx]
        res["hungarian_idx"] = hung_idx.astype(np.int64)
        res["hungarian_mean_expected_ocf"] = float(hung_ocf.mean())
        res["mbr_hungarian_agree"] = float((pred_idx == hung_idx).mean())
    return res


def _resolve_api(api=None):
    """Resolve encoder API callables from dict/module or current globals (inline notebook mode)."""
    required = ("block_features", "ensemble_scores", "self_train_round", "gaussian_scores")
    optional = (
        "component_scores",
        "clip_member_embeddings",
        "clip_scores_from_embeddings",
        "enc_member_outputs",
        "member_outputs",
    )
    out = {}
    for k in required + optional:
        if isinstance(api, dict) and k in api:
            out[k] = api[k]
        elif api is not None and hasattr(api, k):
            out[k] = getattr(api, k)
        elif k in globals():
            out[k] = globals()[k]
        elif k in required:
            raise RuntimeError(f"Missing encoder API function '{k}'; pass api=v2_models or inline it.")
        else:
            out[k] = None
    if out["enc_member_outputs"] is None and out["member_outputs"] is not None:
        out["enc_member_outputs"] = lambda ens, flat, slot, cand_desc: out["member_outputs"](
            ens, flat, None, slot, cand_desc
        )
    return out


def _session_to_slot(sess_key) -> int:
    if isinstance(sess_key, int):
        return sess_key
    s = str(sess_key).lower()
    if s.startswith("session") and s[7:].isdigit():
        return int(s[7:]) - 1
    raise ValueError(f"Cannot infer session slot from {sess_key!r}")


def _select_clip_tau(cur: dict, n_reps) -> float:
    mean_reps = float(np.mean(np.asarray(n_reps, dtype=np.float32)))
    if mean_reps <= 1.5 and "tau_1" in cur:
        return float(cur["tau_1"])
    return float(cur.get("tau_4", cur.get("tau", 1.0)))


@torch.inference_mode()
def cross_session_enc_eb_scores(
    per_block_enc_mouts: list,
    per_block_P: list,
    per_block_nreps: list,
    gaussian_scores_fn,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.5,
) -> list:
    """Spike-space mice2 cross-session Empirical-Bayes template re-scoring on OCFSpikeEncoder.

    Aligns each other block's raw Task-1 spike observations into block b via their
    self-trained readout gain/bias (g, b) and eigenbasis Q, then shrinks a + b*mu_c
    toward confidence-weighted (p^2) cross-session spike means.
    """
    n_blocks = len(per_block_enc_mouts)
    n_members = len(per_block_enc_mouts[0])
    out_scores = []
    for b in range(n_blocks):
        acc = None
        for m in range(n_members):
            cur = per_block_enc_mouts[b][m]
            base_mean = cur["mean"]  # (C, D)
            dev, dt = base_mean.device, base_mean.dtype
            c_num, dim = base_mean.shape
            has_align = ("pred_raw" in cur) and ("g" in cur) and ("b" in cur) and ("Q" in cur.get("calib", {}))
            if has_align:
                g_b = cur["g"].to(device=dev, dtype=dt)
                b_b = cur["b"].to(device=dev, dtype=dt)
                q_b = torch.as_tensor(cur["calib"]["Q"], device=dev, dtype=dt)
            w_sum = torch.zeros(c_num, device=dev, dtype=dt)
            p_sum = torch.zeros((c_num, dim), device=dev, dtype=dt)
            for k in range(n_blocks):
                if k == b:
                    continue
                mk = per_block_enc_mouts[k][m]
                pk = torch.as_tensor(per_block_P[k], device=dev, dtype=dt)  # (N_k, C)
                wk = pk.square()  # confidence-weighted: uniform 1/C -> ~0, peaked -> ~1
                if has_align and ("pred_raw" in mk) and ("g" in mk) and ("b" in mk):
                    raw_k = mk["pred_raw"].to(device=dev, dtype=dt)
                    g_k = mk["g"].to(device=dev, dtype=dt).clamp_min(0.25)
                    b_k = mk["b"].to(device=dev, dtype=dt)
                    pred_k = (((raw_k - b_k) / g_k) * g_b + b_b) @ q_b
                else:
                    pred_k = mk["pred"].to(device=dev, dtype=dt)
                w_sum = w_sum + wk.sum(dim=0)
                p_sum = p_sum + wk.T @ pred_k
            other_mean = p_sum / w_sum.clamp_min(1e-6).unsqueeze(1)
            alpha = (w_sum / (w_sum + float(eb_prior_n))).clamp(0.0, float(eb_max_alpha))
            eb_mean = (1.0 - alpha[:, None]) * base_mean + alpha[:, None] * other_mean
            ll = gaussian_scores_fn(
                cur["pred"], None, cur["calib"], per_block_nreps[b], cand_mean=eb_mean
            ).detach().float().cpu().numpy()
            acc = ll if acc is None else (acc + ll)
        out_scores.append((acc / float(n_members)).astype(np.float32))
    return out_scores


@torch.inference_mode()
def cross_session_clip_eb_scores(
    per_block_clip_mouts: list,
    per_block_P: list,
    per_block_nreps: list,
    clip_scores_fn,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.4,
) -> list:
    """Embedding-space 4-sess soft Empirical-Bayes prototype pooling for CLIP members.

    Pools unit-normalized brain embeddings u_k from other Task-1 blocks with p^2
    confidence gating so uncertain rows never propagate swaps, shrinks V_c toward
    the cross-session prototype, re-normalizes, and re-scores in calibrated nats.
    """
    n_blocks = len(per_block_clip_mouts)
    n_members = len(per_block_clip_mouts[0])
    out_scores = []
    for b in range(n_blocks):
        acc = None
        for m in range(n_members):
            cur = per_block_clip_mouts[b][m]
            base_v = cur["V"]  # (C, D) unit-normalized
            dev, dt = base_v.device, base_v.dtype
            c_num, dim = base_v.shape
            w_sum = torch.zeros(c_num, device=dev, dtype=dt)
            u_sum = torch.zeros((c_num, dim), device=dev, dtype=dt)
            for k in range(n_blocks):
                if k == b:
                    continue
                pk = torch.as_tensor(per_block_P[k], device=dev, dtype=dt)  # (N_k, C)
                wk = pk.square()
                uk = per_block_clip_mouts[k][m]["u"].to(device=dev, dtype=dt)  # (N_k, D)
                w_sum = w_sum + wk.sum(dim=0)
                u_sum = u_sum + wk.T @ uk
            other_proto = u_sum / w_sum.clamp_min(1e-6).unsqueeze(1)
            alpha = (w_sum / (w_sum + float(eb_prior_n))).clamp(0.0, float(eb_max_alpha))
            eb_v = F.normalize((1.0 - alpha[:, None]) * base_v + alpha[:, None] * other_proto, dim=-1)
            tau = _select_clip_tau(cur, per_block_nreps[b])
            ll = clip_scores_fn(cur["u"], eb_v, tau).detach().float().cpu().numpy()
            acc = ll if acc is None else (acc + ll)
        out_scores.append((acc / float(n_members)).astype(np.float32))
    return out_scores


@torch.inference_mode()
def cross_session_eb_scores(
    per_block_enc_mouts: list,
    per_block_P: list,
    per_block_nreps: list,
    gaussian_scores_fn,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.5,
    per_block_clip_mouts: list = None,
    clip_scores_fn=None,
    clip_eb_prior_n: float = 2.0,
    clip_eb_max_alpha: float = 0.4,
    apply_enc_eb: bool = True,
    apply_clip_eb: bool = False,
    fusion_weights=None,
    base_ll_enc: list = None,
    base_ll_clip: list = None,
):
    """Unified cross-session Empirical-Bayes re-scoring for Task 1.

    Supports both:
    - Spike-space mice2 EB on OCFSpikeEncoder members (`apply_enc_eb=True`)
    - Embedding-space 4-sess EB on CLIP members (`apply_clip_eb=True`)

    When `per_block_clip_mouts` is None and `apply_clip_eb` is False, returns a
    `list[np.ndarray]` of encoder EB scores (backward-compatible signature).
    Otherwise returns `dict(ll_clip=list, ll_enc=list, ll_fused=list)`.
    """
    if per_block_clip_mouts is None and not apply_clip_eb:
        return cross_session_enc_eb_scores(
            per_block_enc_mouts, per_block_P, per_block_nreps, gaussian_scores_fn,
            eb_prior_n=eb_prior_n, eb_max_alpha=eb_max_alpha,
        )

    n_blocks = len(per_block_P)
    if apply_enc_eb and per_block_enc_mouts and len(per_block_enc_mouts[0]) > 0:
        ll_enc = cross_session_enc_eb_scores(
            per_block_enc_mouts, per_block_P, per_block_nreps, gaussian_scores_fn,
            eb_prior_n=eb_prior_n, eb_max_alpha=eb_max_alpha,
        )
    else:
        ll_enc = list(base_ll_enc) if base_ll_enc is not None else [
            np.zeros_like(per_block_P[b], dtype=np.float32) for b in range(n_blocks)
        ]

    if apply_clip_eb and per_block_clip_mouts and len(per_block_clip_mouts[0]) > 0 and clip_scores_fn is not None:
        ll_clip = cross_session_clip_eb_scores(
            per_block_clip_mouts, per_block_P, per_block_nreps, clip_scores_fn,
            eb_prior_n=clip_eb_prior_n, eb_max_alpha=clip_eb_max_alpha,
        )
    else:
        ll_clip = list(base_ll_clip) if base_ll_clip is not None else [
            np.zeros_like(per_block_P[b], dtype=np.float32) for b in range(n_blocks)
        ]

    if fusion_weights is None:
        w_list = [(0.5, 0.5)] * n_blocks
    elif isinstance(fusion_weights, (tuple, list)) and len(fusion_weights) == 2 and not isinstance(fusion_weights[0], (tuple, list)):
        w_list = [(float(fusion_weights[0]), float(fusion_weights[1]))] * n_blocks
    else:
        w_list = [(float(wc), float(we)) for wc, we in fusion_weights]

    ll_fused = [
        (wc * ll_clip[b] + we * ll_enc[b]).astype(np.float32)
        for b, (wc, we) in enumerate(w_list)
    ]
    return {"ll_clip": ll_clip, "ll_enc": ll_enc, "ll_fused": ll_fused}


def _decode_branch_diag(ll: np.ndarray, ocf_340: np.ndarray, T: float, compute_hungarian: bool) -> dict:
    p = sinkhorn_square(ll, T=T)
    m = mbr_decode(p, ocf_340, compute_hungarian=compute_hungarian)
    return {
        "mean_max_prob": m["mean_max_prob"],
        "mbr_hungarian_agree": m.get("mbr_hungarian_agree", float("nan")),
        "mean_expected_ocf": m["mean_expected_ocf"],
        "unique_preds": m["unique_preds"],
    }


def _fmt_diag(label: str, d: dict, n_cand: int) -> str:
    ha = d.get("mbr_hungarian_agree", float("nan"))
    ha_s = f"{ha:.3f}" if np.isfinite(ha) else "n/a"
    return (
        f"  {label:<9s}: maxP={d['mean_max_prob']:.3f}  HungAgree={ha_s}  "
        f"ExpOCF={d['mean_expected_ocf']:.2f}  uniq={d['unique_preds']}/{n_cand}"
    )


def _score_components(fns: dict, ens: dict, flat, seq, slot: int, cand_desc, n_reps) -> dict:
    if fns["component_scores"] is not None:
        return fns["component_scores"](ens, flat, seq, slot, cand_desc, n_reps)
    sc = fns["ensemble_scores"](ens, flat, seq, slot, cand_desc, n_reps)
    return {"ll_clip": np.zeros_like(sc), "ll_enc": sc, "ll_fused": sc, "w_clip": 0.0, "w_enc": 1.0}


def _resolve_fusion_weights(fusion_weights, mouse: str):
    """Resolve optional Task 1 fusion weight override -> (w_clip, w_enc) or None (use ens default)."""
    if fusion_weights is None:
        return None
    if isinstance(fusion_weights, dict):
        if mouse in fusion_weights:
            w = fusion_weights[mouse]
        elif str(mouse).lower() in fusion_weights:
            w = fusion_weights[str(mouse).lower()]
        else:
            return None
        if w is None:
            return None
        return (float(w[0]), float(w[1]))
    if isinstance(fusion_weights, (tuple, list)) and len(fusion_weights) == 2:
        return (float(fusion_weights[0]), float(fusion_weights[1]))
    raise ValueError(
        f"Invalid fusion_weights={fusion_weights!r}; expected None, (w_clip, w_enc), or per-mouse dict."
    )


def run_task1_decode(
    ens: dict,
    t1_blocks: dict,
    cand_desc,
    ocf_340: np.ndarray,
    mouse: str,
    T: float = 1.5,
    st_steps: int = 200,
    st_l2: float = 30.0,
    enable_self_train: bool = True,
    enable_mice2_eb: bool = True,
    enable_clip_eb: bool = True,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.5,
    clip_eb_prior_n: float = 2.0,
    clip_eb_max_alpha: float = 0.4,
    soft_fuse_weight: float = 0.0,
    fusion_weights=None,
    decision_mode: str = "hungarian",
    compute_hungarian: bool = True,
    verbose: bool = True,
    api=None,
) -> dict:
    """Orchestrate full Task 1 decoding for one mouse across its Task 1 session blocks:
    initial scoring -> Sinkhorn(T) -> 1-round self_train_round -> re-score ->
    cross-session EB (mice2 spike-space + 4-sess CLIP) -> final Sinkhorn(T) + decision_mode.

    fusion_weights: optional Task 1 fusion weight override (without mutating ens["fusion_session"]):
      - None: use ens["fusion_session"] (auto-fit weights from component_scores)
      - (w_clip, w_enc): fixed tuple applied to all blocks for this mouse
      - dict: per-mouse mapping, e.g. {"mice1": (0.25, 1.0), "mice2": (0.05, 1.0)}
    decision_mode: "hungarian" (exact 1-to-1 linear_sum_assignment(-P_final) when square N == C,
      falling back to MBR if N != C) or "mbr" (Minimum Bayes Risk).
    """
    mode_req = str(decision_mode).lower().strip()
    if mode_req not in ("hungarian", "mbr"):
        raise ValueError(f"Invalid decision_mode={decision_mode!r}; expected 'hungarian' or 'mbr'.")
    fns = _resolve_api(api)
    override_w = _resolve_fusion_weights(fusion_weights, mouse)
    sess_keys = list(t1_blocks.keys())
    st_ll_clip, st_ll_enc, st_ll_fused, st_weights = [], [], [], []
    st_P, enc_mouts_all, clip_mouts_all, nreps_all = [], [], [], []
    diag_blocks = {}

    for sk in sess_keys:
        blk = t1_blocks[sk]
        base_slot = _session_to_slot(blk.get("session", sk))
        n_reps = blk["n_reps"]
        flat0, seq0 = fns["block_features"](blk, ens, base_slot)
        comp0 = _score_components(fns, ens, flat0, seq0, base_slot, cand_desc, n_reps)
        if override_w is not None:
            wc0, we0 = override_w
            ll_fused_0 = (wc0 * comp0["ll_clip"] + we0 * comp0["ll_enc"]).astype(np.float32)
        else:
            ll_fused_0 = comp0["ll_fused"]
        p0 = sinkhorn_square(ll_fused_0, T=T)

        if enable_self_train and st_steps > 0:
            ens_b, slot_b = fns["self_train_round"](
                ens, blk, base_slot, p0, cand_desc, weights=None, steps=st_steps, l2=st_l2
            )
            flat_b, seq_b = fns["block_features"](blk, ens_b, base_slot)
            comp1 = _score_components(fns, ens_b, flat_b, seq_b, slot_b, cand_desc, n_reps)
        else:
            ens_b, slot_b, flat_b, seq_b, comp1 = ens, base_slot, flat0, seq0, comp0

        if override_w is not None:
            wc, we = override_w
            ll_fused_1 = (wc * comp1["ll_clip"] + we * comp1["ll_enc"]).astype(np.float32)
        else:
            wc, we = float(comp1["w_clip"]), float(comp1["w_enc"])
            ll_fused_1 = comp1["ll_fused"]
        p1 = sinkhorn_square(ll_fused_1, T=T)
        st_ll_clip.append(comp1["ll_clip"])
        st_ll_enc.append(comp1["ll_enc"])
        st_ll_fused.append(ll_fused_1)
        st_weights.append((wc, we))
        st_P.append(p1)
        nreps_all.append(n_reps)
        enc_mouts_all.append(
            fns["enc_member_outputs"](ens_b, flat_b, slot_b, cand_desc)
            if fns["enc_member_outputs"] is not None else []
        )
        clip_mouts_all.append(
            fns["clip_member_embeddings"](ens_b, flat_b, seq_b, slot_b, cand_desc)
            if fns["clip_member_embeddings"] is not None else []
        )
        diag_blocks[sk] = {"init_max_p": float(p0.max(axis=1).mean()), "st_max_p": float(p1.max(axis=1).mean())}

    any_enc_weight = any(we != 0.0 for _, we in st_weights)
    any_clip_weight = any(wc != 0.0 for wc, _ in st_weights)
    use_enc_eb = bool(
        enable_mice2_eb and any_enc_weight and (str(mouse).lower() == "mice2")
        and (len(sess_keys) > 1) and len(enc_mouts_all[0]) > 0
    )
    use_clip_eb = bool(
        enable_clip_eb and any_clip_weight and (len(sess_keys) > 1)
        and len(clip_mouts_all[0]) > 0 and fns["clip_scores_from_embeddings"] is not None
    )
    use_eb = use_enc_eb or use_clip_eb
    if use_eb:
        eb_out = cross_session_eb_scores(
            enc_mouts_all, st_P, nreps_all, fns["gaussian_scores"],
            eb_prior_n=eb_prior_n, eb_max_alpha=eb_max_alpha,
            per_block_clip_mouts=clip_mouts_all, clip_scores_fn=fns["clip_scores_from_embeddings"],
            clip_eb_prior_n=clip_eb_prior_n, clip_eb_max_alpha=clip_eb_max_alpha,
            apply_enc_eb=use_enc_eb, apply_clip_eb=use_clip_eb,
            fusion_weights=st_weights, base_ll_enc=st_ll_enc, base_ll_clip=st_ll_clip,
        )
        final_ll_clip, final_ll_enc, final_ll_fused = eb_out["ll_clip"], eb_out["ll_enc"], eb_out["ll_fused"]
    else:
        final_ll_clip, final_ll_enc, final_ll_fused = st_ll_clip, st_ll_enc, st_ll_fused

    results = {}
    n_cand = int(len(ocf_340))
    ocf_f64 = np.asarray(ocf_340, dtype=np.float64)
    for idx, sk in enumerate(sess_keys):
        p_final = sinkhorn_square(final_ll_fused[idx], T=T)
        if use_eb and soft_fuse_weight > 0.0:
            w = float(np.clip(soft_fuse_weight, 0.0, 1.0))
            p_final = (1.0 - w) * p_final + w * st_P[idx]
            p_final = p_final / np.maximum(p_final.sum(axis=1, keepdims=True), 1e-12)
        mbr = mbr_decode(p_final, ocf_340, compute_hungarian=compute_hungarian)
        use_hung = (mode_req == "hungarian") and (p_final.ndim == 2) and (p_final.shape[0] == p_final.shape[1])
        active_mode = "hungarian" if use_hung else "mbr"
        if use_hung:
            p_f64 = np.asarray(p_final, dtype=np.float64)
            hung_idx = linear_sum_assignment(-p_f64)[1].astype(np.int64)
            expected_mat = p_f64 @ ocf_f64.T
            hung_exp_ocf = expected_mat[np.arange(len(p_f64)), hung_idx].astype(np.float32)
            mbr_pred_idx = mbr["pred_idx"]
            mbr["mbr_pred_idx"] = mbr_pred_idx
            mbr["mbr_mean_expected_ocf"] = mbr["mean_expected_ocf"]
            mbr["mbr_unique_preds"] = mbr["unique_preds"]
            mbr["pred_idx"] = hung_idx
            mbr["hungarian_idx"] = hung_idx
            mbr["expected_ocf"] = hung_exp_ocf
            mbr["mean_expected_ocf"] = float(hung_exp_ocf.mean())
            mbr["unique_preds"] = int(len(np.unique(hung_idx)))
            mbr["mbr_hungarian_agree"] = float((mbr_pred_idx == hung_idx).mean())
        mbr["decision_mode"] = active_mode
        clip_diag = _decode_branch_diag(final_ll_clip[idx], ocf_340, T, compute_hungarian) if np.any(final_ll_clip[idx] != 0) else None
        enc_diag = _decode_branch_diag(final_ll_enc[idx], ocf_340, T, compute_hungarian) if np.any(final_ll_enc[idx] != 0) else None
        wc, we = st_weights[idx]
        if verbose:
            print(f"[Task1 {mouse} {sk}] mode={active_mode} w=({wc:.2f},{we:.2f}) EB(enc={use_enc_eb},clip={use_clip_eb})", flush=True)
            if clip_diag is not None:
                print(_fmt_diag("CLIP-only", clip_diag, n_cand), flush=True)
            if enc_diag is not None:
                print(_fmt_diag("Enc-only", enc_diag, n_cand), flush=True)
            print(_fmt_diag("Fused", mbr, n_cand), flush=True)
        uniq_thresh = 150 if n_cand >= 340 else max(1, int(0.45 * n_cand))
        if mbr["mean_max_prob"] < 0.10 or mbr["unique_preds"] < uniq_thresh:
            print(
                f"[WARNING][Task1 {mouse} {sk}] Potential miscalibration/collapse: "
                f"mean_maxP={mbr['mean_max_prob']:.4f} (<0.10) or uniq={mbr['unique_preds']}/{n_cand} (<{uniq_thresh})!",
                flush=True,
            )
        mbr.update({
            "P": p_final, "sample_ids": t1_blocks[sk].get("sample_ids"),
            "eb_applied": use_eb, "enc_eb_applied": use_enc_eb, "clip_eb_applied": use_clip_eb,
            "w_clip": wc, "w_enc": we, "clip_diag": clip_diag, "enc_diag": enc_diag,
        })
        mbr.update(diag_blocks[sk])
        results[sk] = mbr
    return {"mouse": mouse, "decision_mode": mode_req, "eb_applied": use_eb, "enc_eb_applied": use_enc_eb, "clip_eb_applied": use_clip_eb, "blocks": results}
