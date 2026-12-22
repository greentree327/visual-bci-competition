# Download results.json + log of the kernel (one request; stops on 429) and print the arm x mouse table.
# usage: python fetch.py [fetch]     (without 'fetch': only tabulate dl/results.json)
import sys, os, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; D = HERE + 'dl/'; os.makedirs(D, exist_ok=True); NAME = 'siclink-enc-aug-1'
if len(sys.argv) > 1 and sys.argv[1] == 'fetch':
    r = subprocess.run(['curl', '-s', '-m', '120', '-w', '\n%{http_code}', f'https://www.kaggle.com/api/v1/kernels/output?userName=heyyousum&kernelSlug={NAME}'], capture_output=True, text=True)
    body, code = r.stdout.rsplit('\n', 1)
    if code != '200': raise SystemExit(f'output endpoint answered {code}: {body[:300]}')
    d = json.loads(body); log = d.get('log', '')
    try: log = ''.join(x.get('data', '') for x in json.loads(log))
    except Exception: pass
    open(D + 'kernel.log', 'w').write(log); print('files', [f['fileName'] for f in d.get('files', [])], 'log bytes', len(log))
    for f in d.get('files', []):
        if f['fileName'] == 'results.json':
            rr = subprocess.run(['curl', '-s', '-L', '-m', '300', '-o', D + 'results.json', '-w', '%{http_code}', f['url']], capture_output=True, text=True); print('results.json', rr.stdout)
R = json.load(open(D + 'results.json')); A = R['arms']; out = []
for hv in ('emb', 'lso'):
    for view in ('b5', 'b5+w4'):
        out.append(f'\n### herr={hv}, view {view}: top1 / one-to-one (Sinkhorn T=1) / one-to-one T=1.5 / NLL(T=1.5), delta vs ref in brackets\n')
        out.append('| arm | n | mice1 top1 | mice1 1-1 | mice1 1-1(1.5) | mice1 NLL | mice2 top1 | mice2 1-1 | mice2 1-1(1.5) | mice2 NLL |\n|---|---|---|---|---|---|---|---|---|---|')
        for arm, X in A.items():
            t2 = X.get('t2', {})
            if 'error' in t2: out.append(f'| {arm} | - | not evaluated: {t2["error"].strip().splitlines()[-1][:80]} |'); continue
            row = [arm, str(len(X.get('t2_models', [])))]
            for m in ('mice1', 'mice2'):
                try:
                    v = t2[hv][m]['var']['a0.5_h1'][view]; r = A['ref']['t2'][hv][m]['var']['a0.5_h1'][view]
                    row += [f'{v[k]:.3f} ({v[k] - r[k]:+.3f})' for k in ('top1', 'sk', 'sk15', 'nll15')]
                except Exception: row += ['-'] * 4
            out.append('| ' + ' | '.join(row) + ' |')
open(D + 'table.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
print('\nwall_sec', R.get('wall_sec'), 'train_rc', R.get('train_rc'), 'models', len(R.get('train', [])))
for l in R.get('summary', []):
    if 'REFCHECK' in l: print(l)
