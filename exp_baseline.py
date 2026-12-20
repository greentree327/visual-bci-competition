"""Measure EXACT baseline performance of current colab_kaggle_submission.py on Task 2 & Task 3 CV."""
import time
import numpy as np
import torch
from bench import (
    DEVICE, N_IMAGES, N_UNITS, load_images, load_mouse_train_bin,
    eval_similarity, score_images_ocf,
)
import colab_kaggle_submission as cks


def run_baseline_eval(epochs: int = 65, n_models: int = 2):
    t0 = time.time()
    _, bf, _ = load_images()
    img_desc_raw, quad_raw, p4_raw, lay_raw, dir_norm_tr = cks.compute_visual_targets(bf, DEVICE)
    o_fast = cks.compute_o_fast_gpu(dir_norm_tr, DEVICE)

    im, isd = img_desc_raw.mean(0, keepdims=True), img_desc_raw.std(0, keepdims=True) + 1e-5
    img_desc_tr = ((img_desc_raw - im) / isd).to(DEVICE)
    qm, qsd = quad_raw.mean(0, keepdims=True), quad_raw.std(0, keepdims=True) + 1e-5
    quad_tr = ((quad_raw - qm) / qsd).to(DEVICE)
    p4_flat = p4_raw.reshape(len(p4_raw), -1)
    pm, psd = p4_flat.mean(0, keepdims=True), p4_flat.std(0, keepdims=True) + 1e-5
    p4_tr = ((p4_flat - pm) / psd).to(DEVICE)
    lm, lsd = lay_raw.mean(0, keepdims=True), lay_raw.std(0, keepdims=True) + 1e-5
    lay_tr = ((lay_raw - lm) / lsd).to(DEVICE)

    arch_specs = [("dilated", 42), ("tconv", 101), ("dilated", 202), ("tconv", 303)][:n_models]
    print(f"=== BASELINE (colab_kaggle_submission.py, n_models={n_models}, epochs={epochs}) ===", flush=True)

    t2_ocfs, t3_ocfs = [], []
    for mouse in ("mice1", "mice2"):
        U = N_UNITS[mouse]
        raw_all = load_mouse_train_bin(mouse, bin_ms=5)  # (4, 2748, 4, U, 50)

        # ---- TASK 2 CV: train on s1,s2,s3 -> test on s4 (4-rep avg) ----
        # (Exact mirror of s1..s4 -> s5!)
        tr_sessions = [0, 1, 2]
        val_sess = 3
        tr_fl_avg, tr_sq_avg, tr_fl_s, tr_sq_s = [], [], [], []
        for si in tr_sessions:
            raw5 = raw_all[si]
            fl_s, sq_s = cks.build_psth(raw5)
            fl_a, sq_a = cks.build_psth_from_avg(raw5.mean(1))
            mf_a, sf_a = fl_a.mean(0, keepdims=True), np.maximum(fl_a.std(0, keepdims=True), 1e-5)
            mq_a, sqs_a = sq_a.mean(0, keepdims=True), np.maximum(sq_a.std(0, keepdims=True), 1e-5)
            tr_fl_avg.append(torch.as_tensor(((fl_a - mf_a) / sf_a).astype(np.float32), device=DEVICE))
            tr_sq_avg.append(torch.as_tensor(((sq_a - mq_a) / sqs_a).astype(np.float32), device=DEVICE))
            mf_s = fl_s.reshape(-1, fl_s.shape[-1]).mean(0, keepdims=True)
            sf_s = np.maximum(fl_s.reshape(-1, fl_s.shape[-1]).std(0, keepdims=True), 1e-5)
            mq_s = sq_s.reshape(-1, U, 25).mean(0, keepdims=True)
            sqs_s = np.maximum(sq_s.reshape(-1, U, 25).std(0, keepdims=True), 1e-5)
            tr_fl_s.append(torch.as_tensor(((fl_s - mf_s) / sf_s).astype(np.float32), device=DEVICE))
            tr_sq_s.append(torch.as_tensor(((sq_s - mq_s) / sqs_s).astype(np.float32), device=DEVICE))

        # Pad to 4 entries? train_clip_model loops permutation(4) — run a quick copy matching exact hyperparams
        def train_3s(arch, seed, use_sa, cd_aug):
            torch.manual_seed(seed)
            np.random.seed(seed)
            flat_dim = tr_fl_avg[0].shape[-1]
            m = cks.MultiTaskBrainCLIP(
                n_units=U, flat_dim=flat_dim, img_dim=img_desc_tr.shape[1],
                arch=arch, n_sessions=len(tr_fl_avg), emb_dim=256, use_session_adapter=use_sa,
            ).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.10)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
            use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
            for ep in range(1, epochs + 1):
                m.train()
                for sid_int in np.random.default_rng(seed + ep).permutation(len(tr_fl_avg)):
                    sid_int = int(sid_int)
                    perm = torch.randperm(N_IMAGES, device=DEVICE)
                    use_avg = (ep % 2 == 0) if not cd_aug else (ep % 3 != 1)
                    r_choice = torch.randint(0, tr_fl_s[sid_int].shape[1], (N_IMAGES,), device=DEVICE)
                    for s in range(0, N_IMAGES, 256):
                        c_ids = perm[s:s + 256]
                        if len(c_ids) < 2:
                            continue
                        if use_avg:
                            xf = tr_fl_avg[sid_int][c_ids] + 0.25 * torch.randn(len(c_ids), flat_dim, device=DEVICE)
                            xs = tr_sq_avg[sid_int][c_ids] + 0.25 * torch.randn(len(c_ids), U, 25, device=DEVICE)
                        else:
                            r_ids = r_choice[c_ids]
                            xf = tr_fl_s[sid_int][c_ids, r_ids] + 0.35 * torch.randn(len(c_ids), flat_dim, device=DEVICE)
                            xs = tr_sq_s[sid_int][c_ids, r_ids] + 0.35 * torch.randn(len(c_ids), U, 25, device=DEVICE)
                        if cd_aug:
                            xf, xs = cks.apply_cross_day_drift_aug(xf, xs, U, drop_p=0.08)
                        sid_t = torch.full((len(c_ids),), sid_int, dtype=torch.long, device=DEVICE) if use_sa else None
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            u, q_p, p4_p, lay_p = m.encode_brain_all(xf, xs, sid_t)
                            v = m.encode_img(img_desc_tr[c_ids])
                        logits = m.log_temp.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                        labels = torch.arange(len(c_ids), device=DEVICE)
                        loss_clip = 0.5 * (torch.nn.functional.cross_entropy(logits, labels) + torch.nn.functional.cross_entropy(logits.T, labels))
                        loss_aux = (
                            0.25 * torch.nn.functional.mse_loss(q_p.float(), quad_tr[c_ids])
                            + 0.25 * torch.nn.functional.mse_loss(p4_p.float(), p4_tr[c_ids])
                            + 0.20 * torch.nn.functional.mse_loss(lay_p.float(), lay_tr[c_ids])
                        )
                        opt.zero_grad(set_to_none=True)
                        (loss_clip + loss_aux).backward()
                        opt.step()
                sch.step()
            m.eval()
            return m

        di_models = [train_3s(a, sd + 1000, False, True) for a, sd in arch_specs]
        fl_v, sq_v = cks.build_psth_from_avg(raw_all[val_sess].mean(1))
        mf_d, sf_d = fl_v.mean(0, keepdims=True), np.maximum(fl_v.std(0, keepdims=True), 1e-5)
        mq_d, sqs_d = sq_v.mean(0, keepdims=True), np.maximum(sq_v.std(0, keepdims=True), 1e-5)
        xf = torch.as_tensor(((fl_v - mf_d) / sf_d).astype(np.float32), device=DEVICE)
        xs = torch.as_tensor(((sq_v - mq_d) / sqs_d).astype(np.float32), device=DEVICE)
        with torch.no_grad():
            sim = np.zeros((N_IMAGES, N_IMAGES), dtype=np.float32)
            for m in di_models:
                sim += cks.zrow((m.encode_brain(xf, xs, None) @ m.encode_img(img_desc_tr).T).cpu().numpy())
            sim /= len(di_models)
        p_t2 = cks.sinkhorn_log(sim, beta=3.0, n_iter=80, device=DEVICE)
        sel_t2 = np.argmax(p_t2, axis=1)
        r_raw = eval_similarity(sim, assign=None, ocf_n=2748)
        r_sh = eval_similarity(sim, assign=sel_t2, ocf_n=2748)
        from scipy.optimize import linear_sum_assignment
        _, sel_hung = linear_sum_assignment(-p_t2)
        r_hu = eval_similarity(sim, assign=sel_hung, ocf_n=2748)
        print(f"  [Task 2 BASE] {mouse}/s4 | RawArgmax Top1={r_raw['top1']:.1%} Top5={r_raw['top5']:.1%} OCF={r_raw['ocf']:.2f} | SinkhornArgmax Top1={r_sh['top1']:.1%} OCF={r_sh['ocf']:.2f} | SinkhornHung Top1={r_hu['top1']:.1%} OCF={r_hu['ocf']:.2f} ({time.time()-t0:.1f}s)", flush=True)
        t2_ocfs.append(r_sh["ocf"])

        # ---- TASK 3 CV: train on s1(r0,1,2) + s2..s4(r0..3) -> test on s1(r3) ----
        tr_fl_avg, tr_sq_avg, tr_fl_s, tr_sq_s = [], [], [], []
        stats_single = []
        for si in range(4):
            raw5 = raw_all[si, :, :3] if si == 0 else raw_all[si]
            fl_s, sq_s = cks.build_psth(raw5)
            fl_a, sq_a = cks.build_psth_from_avg(raw5.mean(1))
            mf_a, sf_a = fl_a.mean(0, keepdims=True), np.maximum(fl_a.std(0, keepdims=True), 1e-5)
            mq_a, sqs_a = sq_a.mean(0, keepdims=True), np.maximum(sq_a.std(0, keepdims=True), 1e-5)
            tr_fl_avg.append(torch.as_tensor(((fl_a - mf_a) / sf_a).astype(np.float32), device=DEVICE))
            tr_sq_avg.append(torch.as_tensor(((sq_a - mq_a) / sqs_a).astype(np.float32), device=DEVICE))
            mf_s = fl_s.reshape(-1, fl_s.shape[-1]).mean(0, keepdims=True)
            sf_s = np.maximum(fl_s.reshape(-1, fl_s.shape[-1]).std(0, keepdims=True), 1e-5)
            mq_s = sq_s.reshape(-1, U, 25).mean(0, keepdims=True)
            sqs_s = np.maximum(sq_s.reshape(-1, U, 25).std(0, keepdims=True), 1e-5)
            stats_single.append((mf_s, sf_s, mq_s, sqs_s))
            tr_fl_s.append(torch.as_tensor(((fl_s - mf_s) / sf_s).astype(np.float32), device=DEVICE))
            tr_sq_s.append(torch.as_tensor(((sq_s - mq_s) / sqs_s).astype(np.float32), device=DEVICE))

        ad_models = [train_3s(a, sd, True, False) for a, sd in arch_specs]
        fl_v, sq_v = cks.build_psth_from_avg(raw_all[0, :, 3])
        mf_s, sf_s, mq_s, sqs_s = stats_single[0]
        xf = torch.as_tensor(((fl_v - mf_s) / sf_s).astype(np.float32), device=DEVICE)
        xs = torch.as_tensor(((sq_v - mq_s) / sqs_s).astype(np.float32), device=DEVICE)
        sid_t = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            sim3 = np.zeros((N_IMAGES, N_IMAGES), dtype=np.float32)
            for m in ad_models:
                sim3 += cks.zrow((m.encode_brain(xf, xs, sid_t) @ m.encode_img(img_desc_tr).T).cpu().numpy())
            sim3 /= len(ad_models)
        p_t3 = cks.sinkhorn_log(sim3, beta=4.0, n_iter=80, device=DEVICE)
        sel_exp = np.argmax(p_t3 @ o_fast.T, axis=1)
        sel_sh3 = np.argmax(p_t3, axis=1)
        _, sel_hu3 = linear_sum_assignment(-p_t3)
        r3_raw = eval_similarity(sim3, assign=None, ocf_n=2748)
        r3_sh = eval_similarity(sim3, assign=sel_sh3, ocf_n=2748)
        r3_exp = eval_similarity(sim3, assign=sel_exp, ocf_n=2748)
        r3_hu = eval_similarity(sim3, assign=sel_hu3, ocf_n=2748)
        print(f"  [Task 3 BASE] {mouse}/s1r3 | RawArgmax Top1={r3_raw['top1']:.1%} Top5={r3_raw['top5']:.1%} OCF={r3_raw['ocf']:.2f} | SinkhornArgmax Top1={r3_sh['top1']:.1%} OCF={r3_sh['ocf']:.2f} | SinkhornExpOCF Top1={r3_exp['top1']:.1%} OCF={r3_exp['ocf']:.2f} | SinkhornHung Top1={r3_hu['top1']:.1%} OCF={r3_hu['ocf']:.2f} ({time.time()-t0:.1f}s)", flush=True)
        t3_ocfs.append(r3_exp["ocf"])

    print(f"\n=== BASELINE SUMMARY: Task2 mean OCF = {np.mean(t2_ocfs):.2f} | Task3 mean OCF = {np.mean(t3_ocfs):.2f} ===")


if __name__ == "__main__":
    run_baseline_eval(epochs=65, n_models=2)
