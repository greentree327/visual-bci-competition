# usage: python tab.py KERNEL [full]   -> markdown table of the proxy self-training runs of a kernel (dl/KERNEL/results.json)
import sys, json
k = sys.argv[1]; full = len(sys.argv) > 2; res = json.load(open(f'/home/user/work/exp_gpu2/dl/{k}/results.json'))
KEYS = ('tags', 'rounds', 'ep', 'temp', 'unfreeze', 'target', 'chain', 'name', 'mode')
print(f'### {k}\n| run | settings | min | mice1 top1/sk r0 | best-round | last | mice2 top1/sk r0 | best-round | last | nll15 r0->last m1, m2 |\n|---|---|---|---|---|---|---|---|---|---|')
for r in res:
    rc = r['rc']; s = f"{len(rc['tags'])}m {rc.get('unfreeze','slot+th')} T{rc.get('temp',1)} {rc.get('rounds',10)}x{rc.get('ep',20)}ep {rc.get('target','soft')} {rc.get('chain','full')} " + ' '.join(f'{a}={b}' for a, b in rc.items() if a not in KEYS)
    row = [r['name'], s, f"{r['sec']/60:.0f}"]; nl = []
    for m in ('mice1', 'mice2'):
        R = [x[m] for x in r['rounds']]
        if 'top1' not in R[0]: row += ['-'] * 3; continue
        b = max(range(len(R)), key=lambda i: R[i]['sk']); f = lambda x: f"{x['top1']:.3f}/{x['sk']:.3f}"
        row += [f(R[0]), f'r{b} ' + f(R[b]), f(R[-1])]; nl.append(f"{R[0]['nll15']:.2f}->{R[-1]['nll15']:.2f}")
    print('| ' + ' | '.join(row + [', '.join(nl)]) + ' |')
    if full:
        for m in ('mice1', 'mice2'): print('   ', m, ' '.join(f"{x[m].get('top1',0):.3f}/{x[m].get('sk',0):.3f}" for x in r['rounds']))
