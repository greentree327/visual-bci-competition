import sys,numpy as np; z=[np.load(f) for f in sys.argv[1:3]]
for r in range(min(len(q['nll']) for q in z)): f=lambda k:z[1][k][r]-z[0][k][r]; e=lambda d:'%+.4f +- %.4f'%(d.mean(),d.std()/len(d)**.5); print('row',r,'nll %.4f -> %.4f'%(z[0]['nll'][r].mean(),z[1]['nll'][r].mean()),e(f('nll')),'| OCF %.2f -> %.2f'%(z[0]['ocf'][r].mean(),z[1]['ocf'][r].mean()),e(f('ocf')))
