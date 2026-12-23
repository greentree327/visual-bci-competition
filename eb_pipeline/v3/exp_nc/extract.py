# collect the parts of the public Apache-2.0 solution shipeixing/siclink-v10 needed to train its NeuroCLIP network, unchanged except mixed precision (the T4 has no native bfloat16)
import ast
B='/home/user/ext/v10/code_bundle/src/'; W=[('stn_v5.py',['warp_raw_bicubic']),('v6_cross_mouse.py',['DifferentiableGaborDoG']),('exp_r6_track3a_dwhite_gated.py',['SwiGLUBlock']),('v1_pyramid_se.py',['SEBlock2D','SEResBlock2D']),('siclink_core.py',['_bin_per_trial','_raised_cos_per_trial','zscore_session','fit_apply_causal_pre_cond']),('prod_common.py',['preprocess_train_and_test_cross_day']),('neural_decoder.py',['extract_fine_spike_tensors']),('exp_r9_neuroclip_poc.py',['fit_unit_spatial_whitener','make_dual_channel_neural','TemporalAttnBlock','NeuroCLIPNet','train_neuroclip'])]
o='# Parts of "SiClink v10 Open Solution" by shipeixing (Kaggle), Apache License 2.0. Unchanged except float16 + loss scaling in place of bfloat16.\nfrom __future__ import annotations\nimport math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F\nfrom typing import Dict,List,Optional,Tuple\n'
for f,names in W:
    s=open(B+f).read(); T={n.name:n for n in ast.parse(s).body if hasattr(n,'name')}
    for n in names: o+='\n\n'+ast.get_source_segment(s,T[n])
r=[('dtype=torch.bfloat16','dtype=torch.float16'),('            loss.backward()\n','            _sc.scale(loss).backward(); _sc.unscale_(opt)\n'),('            opt.step()\n','            _sc.step(opt); _sc.update()\n'),('    ema_p = None\n    ema_start','    _sc = torch.amp.GradScaler("cuda"); ema_p = None\n    ema_start')]
for a,b in r: assert a in o,a; o=o.replace(a,b)
open('v10parts.py','w').write(o); compile(o,'v10parts','exec'); print(len(o))
