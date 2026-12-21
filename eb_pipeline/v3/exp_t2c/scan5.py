"""T2D: label-free marginal-likelihood profile of the real session-5 transform along dx (and dy) around the fit, first 4 all-session GPU models.
usage: scan5.py MOUSE dx0 dy0 ls0"""
from final import *
m = sys.argv[1]; c = [float(v) for v in sys.argv[2:5]]; d = load(m, 4); enc = EncSet(SETS["gpu"][1][:4], False); h = hscale(m, d["src"]); x = d["xt"].mean(1); L = whitener(d["C"], h)
def ev(dl): T = enc.common(d["mi"], dl, readouts=[None])[0]; return mixll(x, T - T.mean(0), L)[0]
base = ev(c)
log(f"[scan5 {m}] centre {c} mixLL {base:.4f}; x2748 rows = nats total. dx profile (dmixLL*2748): " + " ".join(f"{dx:+.2f}:{(ev([c[0] + dx, c[1], c[2]]) - base) * 2748:+.1f}" for dx in (-2, -1.5, -1, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1, 1.5, 2)))
log(f"[scan5 {m}] dy profile: " + " ".join(f"{dy:+.2f}:{(ev([c[0], c[1] + dy, c[2]]) - base) * 2748:+.1f}" for dy in (-1, -0.5, -0.25, 0.25, 0.5, 1)) + " | log-scale profile: " + " ".join(f"{s:+.2f}:{(ev([c[0], c[1], c[2] + s]) - base) * 2748:+.1f}" for s in (-0.04, -0.02, 0.02, 0.04)))
