# usage: python gen.py NAME | python gen.py smoke      builds build/NAME.py (self-contained kernel script) + its config; never pushes
import sys, os, json, base64, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; COMP = 'siclink-mouse-visual-reconstruction-bci-challenge'
A2 = {"jit": 5, "roll": 5, "thin": 0.3, "crop": 0.5, "udrop": 0.2, "mix": 0.5, "noise": 0.3, "gjit": 1.0}      # fin1 augA2
A1 = {"jit": 3, "roll": 3, "thin": 0.15, "crop": 0.3, "udrop": 0.1, "mix": 0.3, "gjit": 0.5}                  # fin1 augA (used by the fin1 single-view models)
NOMIX = dict(A2, mix=0.)
V42 = [[42, 40, 250]]; V25 = [[25, 0, 250]]; V10 = [[10, 0, 250]]
base = dict(tr=[0, 1, 2], te=3, ncand=1024, pdrop=.5, ep=24, ev=6, aug=A2)
ARMS = [    # in priority order (later arms are skipped first if the time budget runs out)
 ('R42', 'reference dec.py MLP 1024x2, view 42ms from 40ms, aug A2', dict(enc='mlp', views=V42)),
 ('E_tmpl', 'R42 + learned-likelihood logit: -|Lx - a*L*template|^2, template = mean train trials of the candidate in the same session (query excluded), L linear, trained jointly', dict(enc='mlp', views=V42, proto=1, aug=NOMIX)),
 ('G_tmplxs', 'E_tmpl + a second prototype logit from the same glyph in the OTHER sessions (own linear map)', dict(enc='mlp', views=V42, proto=1, xproto=1, aug=NOMIX)),
 ('F_proto', 'LDA-like: linear map, L2 to shrunken leave-one-trial-out prototypes, no glyph CNN', dict(enc='lin', views=V42, tmpl='same', nogly=1, score='l2', pin=.3, aug=NOMIX)),
 ('Rfin42', 'exact fin1 v42 config (aug A, 16 ep, pdrop .3) - must reproduce fin1', dict(enc='mlp', views=V42, aug=A1, ep=16, ev=4, pdrop=.3)),
 ('D_pair', 'R42 + supervised-contrastive trial-pair loss (same glyph, other repeat / other session)', dict(enc='mlp', views=V42, pair=.5)),
 ('A_fac', 'factorised low-rank unit x time encoder on 10 ms bins', dict(enc='fac', views=V10, H=512)),
 ('C_tfu', 'unit-token transformer d128 L3, per-unit tokenizer, 25 ms bins, 36 ep, lr 5e-4', dict(enc='tf', views=V25, utok=1, H=512, lr=5e-4, ep=36, ev=6, pdrop=.3, warm=.1, amp=0)),
 ('B_tcn', 'dilated TCN over time (units = channels) on 10 ms bins, attention + max pooling', dict(enc='tcn', views=V10, H=512, amp=0)),
 ('R25', 'reference dec.py MLP, view 25 ms bins 0-250, aug A2', dict(enc='mlp', views=V25)),
 ('E2_siam', 'siamese: candidate emb = glyph CNN emb + head(MLP encoder(same-session template)), cosine score, zero-init head', dict(enc='mlp', views=V42, tmpl='head', aug=NOMIX)),
 ('C_tfs', 'unit-token transformer, shared tokenizer + unit embedding (the earlier failed design, trained properly)', dict(enc='tf', views=V25, utok=0, H=512, lr=5e-4, ep=36, ev=6, pdrop=.3, warm=.1, amp=0)),
 ('Rfin25', 'exact fin1 v25 config (aug A, 16 ep, pdrop .3) - must reproduce fin1; last = only if time remains', dict(enc='mlp', views=V25, aug=A1, ep=16, ev=4, pdrop=.3)),
]


def jobs(mice_seeds, over=None, only=None):
    J = []
    for arm, desc, kw in ARMS:
        if only and arm not in only: continue
        for m, sd in mice_seeds:
            c = dict(base, **kw); c.update(over or {}); c.update(tag=f'{arm}_{m}_s{sd}', arm=arm, desc=desc, mouse=m, seed=sd); J.append(c)
    return J


name = sys.argv[1]
if name == 'smoke':
    cfg = dict(jobs=jobs([('mice2', 0)], dict(ep=2, ev=1, maxsteps=2, H=64, gch=8, d=32, C=32, R=16)), nproc=1, base=50, nsub=300)
    json.dump(cfg, open(HERE + 'smoke/config.json', 'w')); print('smoke jobs', len(cfg['jobs'])); raise SystemExit
# worker w takes jobs[w::4]: order (m1,s0),(m2,s0),(m2,s1),(m1,s1) puts one mice1 and one mice2 job on each GPU
cfg = dict(jobs=jobs([('mice1', 0), ('mice2', 0), ('mice2', 1), ('mice1', 1)]), nproc=4, base=250, skip_after=125 * 60, stop_after=138 * 60)
BOOT = '''# SiClink spike->glyph decoder architecture bake-off (private). Self-contained. Exports results.json only.
import base64, os, sys, json, subprocess
D = os.environ.get('SIC_SRC', '/tmp/sicsrc/'); os.makedirs(D, exist_ok=True)
if os.environ.get('SIC_CFG'): CONFIG = json.load(open(os.environ['SIC_CFG']))     # local smoke test only
open(D + 'arch.py', 'wb').write(base64.b64decode(SRC)); json.dump(CONFIG, open(D + 'config.json', 'w'))
r = subprocess.run([sys.executable, D + 'arch.py', 'main', D + 'config.json'])
if r.returncode: raise SystemExit(r.returncode)
'''
src = 'import json\n' + f'SRC = "{base64.b64encode(open(HERE + "arch.py", "rb").read()).decode()}"\nCONFIG = json.loads({json.dumps(cfg)!r})\n' + BOOT
open(HERE + f'build/{name}.py', 'w').write(src); json.dump(cfg, open(HERE + f'build/config_{name}.json', 'w'))
print('built', name, 'bytes', len(src), 'jobs', len(cfg['jobs']), '(no push from here: a teammate pushes build/%s.py as a private GPU script kernel, internet off, competition data %s)' % (name, COMP))
