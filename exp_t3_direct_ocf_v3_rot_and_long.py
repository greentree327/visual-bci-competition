"""FAST (~20 min) SURGICAL TEST ON MICE2 (EXACT +-1px matched_energy — NEVER +-2px!):
task-1661 proved skipping +-1px for +-2px lost -0.93 OCF because ocf_native.py matched_energy
uses EXACTLY (-1, 0, +1)! Now tests two clean upgrades keeping EXACT +-1px:
  1. v3_rot:   exact +-1px + max(sc0, sc_rot_rand({-6,-4,+4,+6} deg)) matching ANGLES!
  2. v3_long:  exact +-1px + 80 epochs + stronger reg (drop=0.55, fd=0.16, wce=0.05)!
Evaluates EXACT FULL 2,748 standalone + strict 2-fold OOF inside cached t3_s2_gray_full_mice2.npz
vs prev OOF BEST 21.89 (S2G=21.09, crisp=20.48, v4=19.27)!
"""
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
from exp_t3_direct_ocf_v2 import DirectOCFv2, fast_ocf_loss
from exp_t3_direct_ocf_v3_breakthrough import eval_expected_ocf, load_mouse_data
from exp_t3_direct_ocf_v5_exact_align import rotate_batch
import merge_v5_gray_submission as mg
import v5_core as vc

CACHE = Path("exp_cache")


def train_one(tag, n_u, f_list, fv, s_list, sv, base_logits, img_d, quad_t, lay_t,
              tf_all, te_all, idx_400, tf_400, te_400, use_rot=False, drop=0.50, fd=0.12,
              w_ce=0.06, epochs=50, sh_from=18, seed=1313):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tfs = [torch.as_tensor(x, device=DEVICE) for x in f_list]
    tfa = [x.mean(1) for x in tfs]
    tss = [torch.as_tensor(x, device=DEVICE) for x in s_list]
    tsa = [x.mean(1) for x in tss]
    xfv = torch.as_tensor(fv, device=DEVICE)
    xsv = torch.as_tensor(sv, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
    D = fv.shape[1]

    net = DirectOCFv2(n_u, D, img_d.shape[1], quad_t.shape[1], lay_t.shape[1],
                      base_logits, n_sess=4, hid=512, drop=drop).to(DEVICE)
    ema = deepcopy(net).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.12)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_sur, best_pf, best_ep = -1.0, None, 0
    t1 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        s_ord = list(rng.permutation(4))
        if ep % 2 == 0: s_ord.append(0)
        use_sh = (ep >= sh_from)
        rot_now = use_rot and (ep >= 28)
        ep_o = 0.0; ep_c = 0.0; nb = 0
        for sid in s_ord:
            sid = int(sid)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_single = (rng.random() < 0.85)
            rc = torch.randint(0, tfs[sid].shape[1], (N_IMAGES,), device=DEVICE)
            for st in range(0, N_IMAGES, 128):
                c = perm[st:st+128]
                if len(c) < 2: continue
                if use_single:
                    xf = tfs[sid][c, rc[c]] + 0.42 * torch.randn(len(c), D, device=DEVICE)
                    xs = tss[sid][c, rc[c]] + 0.32 * torch.randn(len(c), n_u, 21, device=DEVICE)
                else:
                    xf = tfa[sid][c] + 0.25 * torch.randn(len(c), D, device=DEVICE)
                    xs = tsa[sid][c] + 0.20 * torch.randn(len(c), n_u, 21, device=DEVICE)
                xf = F.dropout(xf, p=fd, training=True)
                um = (torch.rand(len(c), n_u, 1, device=DEVICE) > fd).float() / (1.0 - fd)
                xs = xs * um
                sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                cc = c.cpu()
                tf_b = tf_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)
                te_b = te_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)
                pred, h = net(xf, xs, sid_t)
                sc0 = fast_ocf_loss(pred, tf_b, te_b, border=8, shifts=use_sh)
                if rot_now:
                    ang = float(rng.choice([-6.0, -4.0, 4.0, 6.0]))
                    sc_r = fast_ocf_loss(rotate_batch(pred, ang), tf_b, te_b, border=8, shifts=True)
                    sc = torch.maximum(sc0, sc_r)
                else:
                    sc = sc0
                u = F.normalize(net.brain_proj(h), dim=1)
                v = F.normalize(net.img_enc(img_d[c]), dim=1)
                lg = net.log_temp.exp().clamp(max=50.0) * (u @ v.T)
                lb = torch.arange(len(c), device=DEVICE)
                loss_ce = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                loss_aux = 0.15 * F.mse_loss(net.quad_head(h), quad_t[c]) + 0.15 * F.mse_loss(net.lay_head(h), lay_t[c])
                loss = -sc.mean() + w_ce * loss_ce + 0.05 * loss_aux
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                decay = 0.99 if ep >= 12 else 0.94
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), net.parameters()):
                        pe.mul_(decay).add_(p, alpha=1.0 - decay)
                ep_o += float(sc.mean().item()); ep_c += float(loss_ce.item()); nb += 1
        sch.step()
        if ep in (25, 35, 45, 50, 60, 70, 80):
            ema.eval()
            with torch.no_grad():
                pv, _ = ema(xfv[idx_400], xsv[idx_400], sid_v[idx_400])
                vs = float(fast_ocf_loss(pv, tf_400, te_400, 8, True).mean().item() * 100.0)
                sc16 = score_images_ocf(np.clip(pv.cpu().numpy() ** 1.6, 0, 1), idx_400)
            print(f"    [{tag:8s} ep{ep:2d}] tr={100*ep_o/nb:5.2f} ce={ep_c/nb:.2f} val_s1={vs:5.2f} | OCF(1.6)={sc16:5.2f} [{time.time()-t1:.0f}s]", flush=True)
            if vs > best_sur:
                best_sur = vs; best_ep = ep
                with torch.no_grad():
                    best_pf = np.concatenate([ema(xfv[s:s+256], xsv[s:s+256], sid_v[s:s+256])[0].cpu().numpy() for s in range(0, N_IMAGES, 256)], 0).astype(np.float32)
    return best_pf, best_ep


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    univ = np.load(CACHE / "univ_tmpl_mean_norm_s80.npy").astype(np.float32)
    base_logits = torch.logit(torch.as_tensor(np.clip(univ, 0.02, 0.98), device=DEVICE))
    img_desc_raw, quad_raw, _, lay_raw, _ = vc.compute_visual_targets(bf, DEVICE)
    def std_t(t): return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)
    tf_all, te_all = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    idx_all = np.arange(N_IMAGES)
    even, odd = idx_all[0::2], idx_all[1::2]
    tf_400 = tf_all[idx_400].to(DEVICE, dtype=torch.float32)
    te_400 = te_all[idx_400].to(DEVICE, dtype=torch.float32)
    from src.ocf.score import score as ocf_score

    mouse = "mice2"
    print(f"=== MICE2 EXACT +-1px: v3_rot & v3_long (prev OOF BEST = 21.89) ===", flush=True)
    n_u, f_list, fv, s_list, sv = load_mouse_data(mouse)
    pf_rot, ep_rot = train_one("v3_rot", n_u, f_list, fv, s_list, sv, base_logits, img_d, quad_t, lay_t,
                               tf_all, te_all, idx_400, tf_400, te_400, use_rot=True, drop=0.50, fd=0.12,
                               w_ce=0.06, epochs=50, sh_from=18, seed=1313)
    np.save(CACHE / "direct_ocf_v3_rot_mice2.npy", pf_rot)
    pf_long, ep_long = train_one("v3_long", n_u, f_list, fv, s_list, sv, base_logits, img_d, quad_t, lay_t,
                                 tf_all, te_all, idx_400, tf_400, te_400, use_rot=False, drop=0.55, fd=0.16,
                                 w_ce=0.05, epochs=80, sh_from=18, seed=1414)
    np.save(CACHE / "direct_ocf_v3_long_mice2.npy", pf_long)

    z = np.load(CACHE / "t3_s2_gray_full_mice2.npz")
    sel, g_out, eg, ec = z["sel"], z["g_out"], z["eg"], z["ec"]
    gz = np.load(CACHE / "direct_ocf_v3_gate_mice2.npz")
    p1 = gz["p1"]
    sim52 = np.load(CACHE / "sim_t3_v52_final_mice2.npy")
    P_g = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 2.5, n_iter=80, device=DEVICE)
    crisp = bf[sel]; gray = np.clip(g_out.astype(np.float32) ** 1.6, 0, 1)
    use_g = eg > ec + 0.005
    gr_only = crisp.copy(); gr_only[use_g] = gray[use_g]
    v_gr = ocf_score(gr_only, bf >= 0.5, device=str(DEVICE), batch_size=64)

    for label, p_list in [
        ("v3_rot", [pf_rot]),
        ("v3_long", [pf_long]),
        ("v3(06,rot,long)", [np.load(CACHE / "direct_ocf_v3_wce06_mice2.npy"), pf_rot, pf_long]),
    ]:
        imgs = [np.clip(x ** 1.9, 0, 1) for x in p_list]
        es = [eval_expected_ocf(im, P_g, tf_all, te_all, K=64, bs=12) for im in imgs]
        vs = [ocf_score(im, bf >= 0.5, device=str(DEVICE), batch_size=64) for im in imgs]
        pk = np.stack(es, 1).argmax(1)
        vd = np.stack(vs, 1)[idx_all, pk]
        thrs = np.linspace(0.015, 0.055, 17)
        op1 = np.zeros(N_IMAGES); pt = []
        for tr, te in [(even, odd), (odd, even)]:
            bt = max(thrs, key=lambda t: np.where(p1[tr] < t, vd[tr], v_gr[tr]).mean())
            pt.append(bt); op1[te] = np.where(p1[te] < bt, vd[te], v_gr[te])
        print(f"  [{label:16s}] standalone={vd.mean():.2f} | 2-fold OOF p1({pt[0]:.3f}/{pt[1]:.3f}) = {op1.mean():.2f} (vs 21.89: {op1.mean()-21.89:+.2f})", flush=True)

    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
