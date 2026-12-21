# summ: low-variance official-OCF estimate per block/prior/rule:  100*acc(all 2748 rows) + (1-acc)*mean official score of the WRONG rows among the 400 scored
import re,glob,os,numpy as np
M='i-r3_0-r3e60_1-r3_2-enc3-rep3_a48_0-enc3-rep3_b64_0'
for lg in sorted(glob.glob('/home/user/work/exp_t3c/logs/d1_mice*.log')):
    for ln in open(lg):
        g=re.match(r'(pLL_(mice\d)_(\d)_(.*)_v6)\.npy (\S+(?: T[\d.]+)?)\s+acc ([\d.]+) .*official\(400\) ([\d.]+) se ([\d.]+)',ln)
        if not g: continue
        base,m,s,var,rule,acc,off,se=g.groups(); fn=f'/home/user/work/exp_t3c/tmp/d1_{base}.npz'
        if not os.path.exists(fn): continue
        o=np.load(fn)[rule.replace(' ','_')]; w=o[o<99.999]; a=float(acc)
        if rule in ('hung','argmax T1.5','mbr_hung T1.5','argmax T1.0','mbr T1.0','mbr_hung T1.0','mbr_hung T2.0'):
            print(f'{m} s{int(s)+1} {"iM5" if var==M else var:4s} {rule:14s} acc_all {a:.4f} | official400 {float(off):.2f}+-{float(se):.2f} | wrong-row mean {w.mean():.2f} (n={len(w)}) | est OCF {100*a+(1-a)*w.mean():.2f}')
