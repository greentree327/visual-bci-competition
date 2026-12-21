from lib3 import *
n = load('/home/user/work/exp_enc2/models/nos4_f-1_s0.pt'); x = X[:64]
with torch.no_grad():
    f = n.core(x); d = torch.tensor([[1.0, -2.0, 0.03], [0.5, 1.0, -0.02]]); th = n.th[:, n.act].mean(1) + d
    ref = n.readout(f, common_th=th)
    for mi in range(2):
        y = readout_common(n, f, mi, th[mi]); u0 = sum(UL[:mi]); print(mi, (y - ref[:, :, u0:u0 + UL[mi]]).abs().max().item(), ref.abs().mean().item())
    from slot import pooled, init_slot, pred
    P = pooled(n, f, 0, th[0]); B, b = init_slot(n, 0, 3); print(pred(P, B, b).shape)
