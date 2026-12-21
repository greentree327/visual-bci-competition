[e1 mice1] core feats 58s; learned source transforms (dx,dy,ls) [[-2.9200000762939453, 0.46000000834465027, -0.07999999821186066], [-0.4300000071525574, 1.7899999618530273, 0.019999999552965164], [3.359999895095825, -2.259999990463257, 0.05999999865889549]]
   fit_delta: best delta [2.25, -0.25, 0.04] mixLL -305.4960 (vs zero -306.2556), 102 evals
[e1 mice1] label-free delta [2.25, -0.25, 0.04] top1 there 0.2962; best-top1 evaluated deltas [((np.float64(2.25), np.float64(-0.25), np.float64(0.04)), 0.2962), ((np.float64(2.0), np.float64(-0.25), np.float64(0.04)), 0.2955), ((np.float64(2.25), np.float64(0.0), np.float64(0.04)), 0.2955)]; at zero 0.2358
[e1 mice1] in-sample residual: mean tau2 0.0042 sig 0.0812 mean G 0.047 | h mean 0.0122
[e1 mice1 s4 blind in-sample] A shared: top1 0.2962 sk1.0 0.3261 nll1.0 3.2281 sk2.0 0.3195 nll2.0 3.1470
[e1 mice1 s4 blind in-sample] A' mean of source readouts: top1 0.2962 sk1.0 0.3275 nll1.0 3.2278 sk2.0 0.3206 nll2.0 3.1465
[e1 mice1 s4 blind in-sample] B shared+G*rbar: top1 0.3395 sk1.0 0.3745 nll1.0 2.9608 sk2.0 0.3705 nll2.0 2.9237
[e1 mice1 s4 blind in-sample] B' meanro+G*rbar: top1 0.3402 sk1.0 0.3741 nll1.0 2.9606 sk2.0 0.3708 nll2.0 2.9232
[e1 mice1 s4 blind in-sample] B'' meanro+rbar: top1 0.0568 sk1.0 0.0771 nll1.0 25.2926 sk2.0 0.0775 nll2.0 13.1090
[e1 mice1 s4 blind in-sample] A' h*0.5: top1 0.2951 sk1.0 0.3271 nll1.0 3.2584 sk2.0 0.3195 nll2.0 3.1269
[e1 mice1 s4 blind in-sample] A' h*2: top1 0.2962 sk1.0 0.3250 nll1.0 3.1795 sk2.0 0.3213 nll2.0 3.1892
[e1 mice1] done 467s
   fit_delta: best delta [2.25, -0.25, 0.04] mixLL -305.4960 (vs zero -306.2556), 102 evals
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
[e2 mice1 in1] T = meanro + 0.0*G*rbar: top1 0.2962 sk1.0 0.3275 nll1.0 3.2278 sk2.0 0.3206 nll2.0 3.1465
[e2 mice1 in1] T = meanro + 0.5*G*rbar: top1 0.3253 sk1.0 0.3624 nll1.0 3.0165 sk2.0 0.3581 nll2.0 3.0045
[e2 mice1 in1] T = meanro + 1.0*G*rbar: top1 0.3402 sk1.0 0.3741 nll1.0 2.9606 sk2.0 0.3708 nll2.0 2.9232
[e2 mice1 in1] T = meanro + 1.5*G*rbar: top1 0.3388 sk1.0 0.3715 nll1.0 3.0388 sk2.0 0.3694 nll2.0 2.8988
[e2 mice1 in1] T = meanro + 2.0*G*rbar: top1 0.3275 sk1.0 0.3599 nll1.0 3.2320 sk2.0 0.3599 nll2.0 2.9272
[e2 mice1 in1] T = meanro + 3.0*G*rbar: top1 0.2922 sk1.0 0.3235 nll1.0 3.9010 sk2.0 0.3282 nll2.0 3.1256
[e2 mice1 in1] per-unit G: top1 0.3355 sk1.0 0.3741 nll1.0 2.9519 sk2.0 0.3697 nll2.0 2.9319
[e2 mice1 in1] G*rbar, noise h*0.5: top1 0.3388 sk1.0 0.3752 nll1.0 2.9902 sk2.0 0.3737 nll2.0 2.9021
[e2 mice1 in1] G*rbar, noise h*1.0: top1 0.3402 sk1.0 0.3741 nll1.0 2.9606 sk2.0 0.3708 nll2.0 2.9232
[e2 mice1 in1] G*rbar, noise h*2.0: top1 0.3424 sk1.0 0.3752 nll1.0 2.9144 sk2.0 0.3686 nll2.0 2.9690
[e2 mice1 in1] only source session 1 residual (G from 4 trials): top1 0.3064 sk1.0 0.3344 nll1.0 3.1807 sk2.0 0.3359 nll2.0 3.0989
[e2 mice1 in1] only source session 2 residual (G from 4 trials): top1 0.3097 sk1.0 0.3552 nll1.0 3.0955 sk2.0 0.3472 nll2.0 3.0388
[e2 mice1 in1] only source session 3 residual (G from 4 trials): top1 0.3126 sk1.0 0.3446 nll1.0 3.1138 sk2.0 0.3446 nll2.0 3.0531
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   gain only round 0: top1 0.3402
   gain only round 1: top1 0.3384
   gain only round 2: top1 0.3410
   gain only round 3: top1 0.3410
   gain only round 4: top1 0.3410
   gain only round 5: top1 0.3410
   gain only round 6: top1 0.3410
[e2 mice1 in1 st] gain only: hist [0.3402, 0.3384, 0.341, 0.341, 0.341, 0.341, 0.341] | top1 0.3410 sk1.0 0.3836 nll1.0 3.0221 sk1.5 0.3857 nll1.5 2.7455 sk2.0 0.3810 nll2.0 2.8089 sk3.0 0.3712 nll3.0 3.2005 (374s)
   gain + A(devs,res) round 0: top1 0.3402
   gain + A(devs,res) round 1: top1 0.2948
   gain + A(devs,res) round 2: top1 0.3206
   gain + A(devs,res) round 3: top1 0.3104
   gain + A(devs,res) round 4: top1 0.3130
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   B round 0: top1 0.3402
   B round 1: top1 0.3504
   B round 2: top1 0.3526
   B round 3: top1 0.3537
   B round 4: top1 0.3533
   B round 5: top1 0.3533
   B round 6: top1 0.3533
[e2 mice1 in1 st] B: hist [0.3402, 0.3504, 0.3526, 0.3537, 0.3533, 0.3533, 0.3533] | top1 0.3533 sk1.0 0.3901 nll1.0 2.9498 sk1.5 0.3916 nll1.5 2.6757 sk2.0 0.3897 nll2.0 2.7366 sk3.0 0.3821 nll3.0 3.1231 (427s)
   devs round 0: top1 0.3402
   devs round 1: top1 0.3413
   devs round 2: top1 0.3428
   devs round 3: top1 0.3424
   devs round 4: top1 0.3428
   devs round 5: top1 0.3424
      devs A-weights median over units [-0.011, 0.001, 0.009] mean|c| [0.064, 0.044, 0.056]
   devs round 6: top1 0.3424
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   G round 0: top1 0.3402
   G round 1: top1 0.3726
   G round 2: top1 0.3799
   G round 3: top1 0.3839
   G round 4: top1 0.3850
   G round 5: top1 0.3839
   G round 6: top1 0.3843
[e2 mice1 in1 st] G: hist [0.3402, 0.3726, 0.3799, 0.3839, 0.385, 0.3839, 0.3843] | top1 0.3843 sk1.0 0.4010 nll1.0 3.4487 sk1.5 0.4068 nll1.5 2.8249 sk2.0 0.4039 nll2.0 2.6735 sk3.0 0.4025 nll3.0 2.8221 (301s)
   BG round 0: top1 0.3402
   BG round 1: top1 0.3748
   BG round 2: top1 0.3879
   BG round 3: top1 0.3941
   BG round 4: top1 0.3956
   BG round 5: top1 0.3948
   BG round 6: top1 0.3937
[e2 mice1 in1 st] BG: hist [0.3402, 0.3748, 0.3879, 0.3941, 0.3956, 0.3948, 0.3937] | top1 0.3937 sk1.0 0.4065 nll1.0 3.4712 sk1.5 0.4079 nll1.5 2.8298 sk2.0 0.4090 nll2.0 2.6674 sk3.0 0.4043 nll3.0 2.8023 (673s)
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
[e2 mice1 in1 blend] (1-0.0)*CNN + 0.0*shift-aware ridge, + G*rbar (mean G 0.047): top1 0.3402 sk1.5 0.3777 nll1.5 2.7916
[e2 mice1 in1 blend] (1-0.15)*CNN + 0.15*shift-aware ridge, + G*rbar (mean G 0.046): top1 0.3479 sk1.5 0.3879 nll1.5 2.7196
[e2 mice1 in1 blend] (1-0.3)*CNN + 0.3*shift-aware ridge, + G*rbar (mean G 0.046): top1 0.3577 sk1.5 0.3861 nll1.5 2.7046
[e2 mice1 in1 blend] (1-0.5)*CNN + 0.5*shift-aware ridge, + G*rbar (mean G 0.047): top1 0.3392 sk1.5 0.3785 nll1.5 2.7798
[e2 mice1 in1 blend] (1-1.0)*CNN + 1.0*shift-aware ridge, + G*rbar (mean G 0.056): top1 0.2438 sk1.5 0.2729 nll1.5 3.4965
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   oracleG round 0: top1 0.3402
   oracleG round 1: top1 0.7828
[e2 mice1 in1 st] oracleG: hist [0.3402, 0.7828] | top1 0.7828 sk1.0 0.8996 nll1.0 0.4576 sk1.5 0.8821 nll1.5 0.6704 sk2.0 0.8664 nll2.0 0.9623 sk3.0 0.8304 nll3.0 1.6360 (134s)
   C round 0: top1 0.3402
   C round 1: top1 0.3624
   C round 2: top1 0.3672
   C round 3: top1 0.3690
   C round 4: top1 0.3690
   C round 5: top1 0.3690
   C round 6: top1 0.3690
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   fit_delta: best delta [-0.25, 1.25, -0.04] mixLL -167.5556 (vs zero -167.5924), 101 evals
[e2 mice2 s4 in1] delta [-0.25, 1.25, -0.04] mean G 0.062
[e2 mice2 in1] T = meanro + 0.0*G*rbar: top1 0.0932 sk1.0 0.1124 nll1.0 5.0723 sk2.0 0.1124 nll2.0 4.9234
[e2 mice2 in1] T = meanro + 0.5*G*rbar: top1 0.1132 sk1.0 0.1343 nll1.0 4.8543 sk2.0 0.1346 nll2.0 4.7765
[e2 mice2 in1] T = meanro + 1.0*G*rbar: top1 0.1205 sk1.0 0.1365 nll1.0 4.8447 sk2.0 0.1405 nll2.0 4.6949
[e2 mice2 in1] T = meanro + 1.5*G*rbar: top1 0.1179 sk1.0 0.1336 nll1.0 5.0208 sk2.0 0.1343 nll2.0 4.6769
[e2 mice2 in1] T = meanro + 2.0*G*rbar: top1 0.1124 sk1.0 0.1259 nll1.0 5.3544 sk2.0 0.1285 nll2.0 4.7195
[e2 mice2 in1] T = meanro + 3.0*G*rbar: top1 0.0964 sk1.0 0.1077 nll1.0 6.3866 sk2.0 0.1077 nll2.0 4.9714
[e2 mice2 in1] per-unit G: top1 0.1212 sk1.0 0.1357 nll1.0 4.8441 sk2.0 0.1386 nll2.0 4.7185
[e2 mice2 in1] G*rbar, noise h*0.5: top1 0.1205 sk1.0 0.1365 nll1.0 4.8778 sk2.0 0.1412 nll2.0 4.6756
[e2 mice2 in1] G*rbar, noise h*1.0: top1 0.1205 sk1.0 0.1365 nll1.0 4.8447 sk2.0 0.1405 nll2.0 4.6949
   fit_delta: best delta [2.25, -0.25, 0.04] mixLL -305.7890 (vs zero -306.4752), 103 evals
[e3 mice1] label-free delta: in-sample [2.25, -0.25, 0.04] cross-fitted [2.25, -0.25, 0.04]
[e3 mice1] h: non-blind cf scale 0.0122, blind cf (honest) 0.0125
[e2 mice2 in1] G*rbar, noise h*2.0: top1 0.1219 sk1.0 0.1368 nll1.0 4.7910 sk2.0 0.1386 nll2.0 4.7346
[e3 mice1 s4] in-sample CNN, encoder only: top1 0.2962 sk1.5 0.3261 nll1.5 3.0317
[e3 mice1 s4] cross-fitted CNN, encoder only: top1 0.2456 sk1.5 0.2787 nll1.5 3.3504
[e2 mice2 in1] only source session 1 residual (G from 4 trials): top1 0.1026 sk1.0 0.1212 nll1.0 5.0019 sk2.0 0.1215 nll2.0 4.8450
[e3 mice1 s4] cross-fitted CNN, encoder only, honest h: top1 0.2460 sk1.5 0.2791 nll1.5 3.3495
[e3 mice1 s4] in-sample CNN + EB residual (mean G 0.047): top1 0.3402 sk1.5 0.3777 nll1.5 2.7916
[e3 mice1 s4] cross-fitted CNN + EB residual (mean G 0.055): top1 0.3046 sk1.5 0.3355 nll1.5 3.0176
[e2 mice2 in1] only source session 2 residual (G from 4 trials): top1 0.1033 sk1.0 0.1205 nll1.0 4.9919 sk2.0 0.1208 nll2.0 4.8380
[e3 mice1 s4] cross-fitted CNN + EB residual, honest h: top1 0.3046 sk1.5 0.3359 nll1.5 3.0171
[e3 mice1 s4] mean(in-sample, cf) + EB (mean G 0.050): top1 0.3304 sk1.5 0.3697 nll1.5 2.8255
[e3 mice1] re-stack [cf CNN, shift-aware ridge] weights: median [0.473, 0.34] 10-90% CNN -0.06-0.78
[e2 mice2 in1] only source session 3 residual (G from 4 trials): top1 0.1030 sk1.0 0.1241 nll1.0 4.9692 sk2.0 0.1266 nll2.0 4.8235
[e2 mice2 s4 in1] delta [-0.25, 1.25, -0.04] mean G 0.062
   G round 0: top1 0.1205
[e3 mice1 s4] re-stack [cfCNN, ridge], encoder only: top1 0.2824 sk1.5 0.3082 nll1.5 3.1515
[e3 mice1 s4] re-stack [cfCNN, ridge] + EB (mean G 0.050): top1 0.3253 sk1.5 0.3584 nll1.5 2.8680
[e3 mice1] slope-only calibration of cf CNN: median slope 0.810
[e3 mice1 s4] slope-calibrated cfCNN + EB (mean G 0.056): top1 0.3042 sk1.5 0.3388 nll1.5 3.0381
   G round 1: top1 0.1419
[e3 mice1 s4] 0.8 in-sample CNN + 0.2 ridge + EB: top1 0.3577 sk1.5 0.3843 nll1.5 2.7080
[e3 mice1 s4] mean of (0.8 in + 0.2 ridge + EB) and (re-stack cf + EB): top1 0.3537 sk1.5 0.3854 nll1.5 2.7268
   G round 2: top1 0.1397
[e3 mice1 s4] 0.4 in + 0.4 cf + 0.2 ridge + EB (mean G 0.048): top1 0.3435 sk1.5 0.3832 nll1.5 2.7437
   G round 3: top1 0.1401
   G round 4: top1 0.1408
   G round 5: top1 0.1412
   G round 6: top1 0.1416
[e2 mice2 in1 st] G: hist [0.1205, 0.1419, 0.1397, 0.1401, 0.1408, 0.1412, 0.1416] | top1 0.1416 sk1.0 0.1485 nll1.0 5.0524 sk1.5 0.1496 nll1.5 4.4722 sk2.0 0.1467 nll2.0 4.4210 sk3.0 0.1441 nll3.0 4.6839 (325s)
   BG round 0: top1 0.1205
   BG round 1: top1 0.1408
   BG round 2: top1 0.1499
   BG round 3: top1 0.1481
   BG round 4: top1 0.1507
   BG round 5: top1 0.1517
   BG round 6: top1 0.1517
[e2 mice2 in1 st] BG: hist [0.1205, 0.1408, 0.1499, 0.1481, 0.1507, 0.1517, 0.1517] | top1 0.1517 sk1.0 0.1521 nll1.0 5.0680 sk1.5 0.1539 nll1.5 4.4656 sk2.0 0.1510 nll2.0 4.4028 sk3.0 0.1514 nll3.0 4.6563 (606s)
[e2 mice2 s4 in1] delta [-0.25, 1.25, -0.04] mean G 0.062
[e2 mice2 in1 blend] (1-0.0)*CNN + 0.0*shift-aware ridge, + G*rbar (mean G 0.062): top1 0.1205 sk1.5 0.1368 nll1.5 4.5897
[e2 mice2 in1 blend] (1-0.15)*CNN + 0.15*shift-aware ridge, + G*rbar (mean G 0.059): top1 0.1270 sk1.5 0.1448 nll1.5 4.5258
[e2 mice2 in1 blend] (1-0.3)*CNN + 0.3*shift-aware ridge, + G*rbar (mean G 0.058): top1 0.1306 sk1.5 0.1492 nll1.5 4.4959
[e2 mice2 in1 blend] (1-0.5)*CNN + 0.5*shift-aware ridge, + G*rbar (mean G 0.059): top1 0.1314 sk1.5 0.1463 nll1.5 4.5091
[e2 mice2 in1 blend] (1-1.0)*CNN + 1.0*shift-aware ridge, + G*rbar (mean G 0.072): top1 0.1099 sk1.5 0.1197 nll1.5 4.7916
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   bl_BG round 0: top1 0.3577
   bl_BG round 1: top1 0.3799
   bl_BG round 2: top1 0.3894
   bl_BG round 3: top1 0.3956
   bl_BG round 4: top1 0.3967
   bl_BG round 5: top1 0.3985
   bl_BG round 6: top1 0.3985
[e2 mice1 in1 st2] bl_BG: hist [0.3577, 0.3799, 0.3894, 0.3956, 0.3967, 0.3985, 0.3985] | top1 0.3985 sk1.0 0.4108 nll1.0 3.3488 sk1.5 0.4159 nll1.5 2.7502 sk2.0 0.4225 nll2.0 2.6102 sk3.0 0.4134 nll3.0 2.7693 (283s)
   bl_BGx4 round 0: top1 0.3577
   bl_BGx4 round 1: top1 0.3548
   bl_BGx4 round 2: top1 0.3610
   bl_BGx4 round 3: top1 0.3581
   bl_BGx4 round 4: top1 0.3588
   bl_BGx4 round 5: top1 0.3595
   bl_BGx4 round 6: top1 0.3599
[e2 mice1 in1 st2] bl_BGx4: hist [0.3577, 0.3548, 0.361, 0.3581, 0.3588, 0.3595, 0.3599] | top1 0.3599 sk1.0 0.3919 nll1.0 2.9702 sk1.5 0.3967 nll1.5 2.6594 sk2.0 0.3963 nll2.0 2.6975 sk3.0 0.3872 nll3.0 3.0611 (637s)
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   t2b-clean round 0: top1 0.3570
   t2b-clean round 1: top1 0.3763
   t2b-clean round 2: top1 0.3908
   fit_delta: best delta [2.5, -0.25, 0.04] mixLL -304.9235 (vs zero -305.8632), 100 evals
   mice1 t3 ens3_blind round 0: top1 0.3785
   mice1 t3 ens3_blind round 1: top1 0.4068
   mice1 t3 ens3_blind round 2: top1 0.4203
   mice1 t3 ens3_blind round 3: top1 0.4210
   mice1 t3 ens3_blind round 4: top1 0.4192
   mice1 t3 ens3_blind round 5: top1 0.4199
   mice1 t3 ens3_blind round 6: top1 0.4189
[final proxy mice1 s4 ens3] delta [2.5, -0.25, 0.04] | init top1 0.3785 sk1.5 0.4181 nll1.5 2.5517 | final top1 0.4189 sk1.0 0.4283 nll1.0 3.1089 sk1.5 0.4309 nll1.5 2.5764 sk2.0 0.4334 nll2.0 2.4668 hung 0.4119 | hist [0.3785, 0.4068, 0.4203, 0.421, 0.4192, 0.4199, 0.4189] (812s)
   fit_delta: best delta [0.25, 1.25, -0.06] mixLL -167.4199 (vs zero -167.4634), 105 evals
   mice2 t3 ens3_blind round 0: top1 0.1390
   mice2 t3 ens3_blind round 1: top1 0.1565
   mice2 t3 ens3_blind round 2: top1 0.1670
   mice2 t3 ens3_blind round 3: top1 0.1638
   mice2 t3 ens3_blind round 4: top1 0.1634
   mice2 t3 ens3_blind round 5: top1 0.1630
   mice2 t3 ens3_blind round 6: top1 0.1641
[final proxy mice2 s4 ens3] delta [0.25, 1.25, -0.06] | init top1 0.1390 sk1.5 0.1608 nll1.5 4.4342 | final top1 0.1641 sk1.0 0.1674 nll1.0 4.8828 sk1.5 0.1685 nll1.5 4.3350 sk2.0 0.1696 nll2.0 4.2976 hung 0.1623 | hist [0.139, 0.1565, 0.167, 0.1638, 0.1634, 0.163, 0.1641] (751s)
   fit_delta: best delta [0.0, 1.75, 0.04] mixLL -305.2825 (vs zero -305.6977), 101 evals
[final real mice1 s5 ens3] delta (dx,dy,logscale) [0.0, 1.75, 0.04] | mean maxP 0.561 | unique glyphs: argmax 2373 mbr 2371 | argmax==mbr 0.954 | init argmax == final argmax 0.660 (800s)
   fit_delta: best delta [-1.0, 1.75, 0.04] mixLL -170.4207 (vs zero -170.5326), 103 evals
[final real mice2 s5 ens3] delta (dx,dy,logscale) [-1.0, 1.75, 0.04] | mean maxP 0.248 | unique glyphs: argmax 2004 mbr 1983 | argmax==mbr 0.840 | init argmax == final argmax 0.465 (579s)
   fit_delta: best delta [2.5, -0.25, 0.04] mixLL -242.1470 (vs zero -242.9977), 103 evals
[evalp proxy_mice1_s4_ens3.npz] T=1.0: NLL 3.109 sinkhorn-argmax acc 0.4283 mean maxP 0.627 (gap +0.199)
[evalp proxy_mice1_s4_ens3.npz] T=1.5: NLL 2.576 sinkhorn-argmax acc 0.4309 mean maxP 0.522 (gap +0.092)
[evalp proxy_mice1_s4_ens3.npz] T=2.0: NLL 2.467 sinkhorn-argmax acc 0.4334 mean maxP 0.435 (gap +0.001)
[evalp proxy_mice1_s4_ens3.npz] T=3.0: NLL 2.654 sinkhorn-argmax acc 0.4334 mean maxP 0.304 (gap -0.129)
[evalp proxy_mice1_s4_ens3.npz] T=4.0: NLL 2.998 sinkhorn-argmax acc 0.4269 mean maxP 0.218 (gap -0.209)
[evalp proxy_mice1_s4_ens3.npz] NLL-best T=2.0 | hung: acc 0.4119 OCF400 55.14±1.96 | argmax: acc 0.4334 OCF400 58.91±1.99 | mbr: acc 0.4301 OCF400 59.07±1.97 | mbr_hung: acc 0.4145 OCF400 56.26±1.97 | rawargmax: acc 0.4189 OCF400 57.44±1.98
[evalp proxy_mice2_s4_ens3.npz] T=1.0: NLL 4.883 sinkhorn-argmax acc 0.1674 mean maxP 0.341 (gap +0.174)
[evalp proxy_mice2_s4_ens3.npz] T=1.5: NLL 4.335 sinkhorn-argmax acc 0.1685 mean maxP 0.216 (gap +0.048)
[evalp proxy_mice2_s4_ens3.npz] T=2.0: NLL 4.298 sinkhorn-argmax acc 0.1696 mean maxP 0.145 (gap -0.025)
[evalp proxy_mice2_s4_ens3.npz] T=3.0: NLL 4.576 sinkhorn-argmax acc 0.1630 mean maxP 0.076 (gap -0.087)
[evalp proxy_mice2_s4_ens3.npz] T=4.0: NLL 4.913 sinkhorn-argmax acc 0.1568 mean maxP 0.046 (gap -0.111)
   mice1 t3 ens3_blind round 0: top1 0.3635
   mice1 t3 ens3_blind round 1: top1 0.3905
   mice1 t3 ens3_blind round 2: top1 0.3981
   mice1 t3 ens3_blind round 3: top1 0.3967
   mice1 t3 ens3_blind round 4: top1 0.3981
   mice1 t3 ens3_blind round 5: top1 0.3967
   mice1 t3 ens3_blind round 6: top1 0.3963
[final proxy mice1 s4 ens3] delta [2.5, -0.25, 0.04] | init top1 0.3635 sk1.5 0.4098 nll1.5 2.6616 | final top1 0.3963 sk1.0 0.4199 nll1.0 3.0199 sk1.5 0.4250 nll1.5 2.5803 sk2.0 0.4221 nll2.0 2.5314 hung 0.4057 | hist [0.3635, 0.3905, 0.3981, 0.3967, 0.3981, 0.3967, 0.3963] (371s)
[comb mice1 s4 ens3] b5: top1 0.4189 sk1.5 0.4309 nll1.5 2.5764 sk2.0 0.4334 nll2.0 2.4668 sk3.0 0.4334 nll3.0 2.6539
[comb mice1 s4 ens3] w4: top1 0.3963 sk1.5 0.4250 nll1.5 2.5803 sk2.0 0.4221 nll2.0 2.5314 sk3.0 0.4221 nll3.0 2.7957
[comb mice1 s4 ens3] mean(b5,w4): top1 0.4363 sk1.5 0.4643 nll1.5 2.3608 sk2.0 0.4582 nll2.0 2.3429 sk3.0 0.4505 nll3.0 2.6318
[comb mice1 s4 ens3] b5 init: top1 0.3785 sk1.5 0.4181 nll1.5 2.5517 sk2.0 0.4141 nll2.0 2.7676 sk3.0 0.3959 nll3.0 3.3169
[comb mice1 s4 ens3] w4 init: top1 0.3635 sk1.5 0.4098 nll1.5 2.6616 sk2.0 0.3959 nll2.0 2.8701 sk3.0 0.3817 nll3.0 3.4151
[comb mice1 s4 ens3] mean init: top1 0.3923 sk1.5 0.4356 nll1.5 2.5162 sk2.0 0.4312 nll2.0 2.7559 sk3.0 0.4159 nll3.0 3.3298
[evalp proxy_mice2_s4_ens3.npz] T=1.0: NLL 4.883 sinkhorn-argmax acc 0.1674 mean maxP 0.341 (gap +0.174)
[evalp proxy_mice2_s4_ens3.npz] T=1.5: NLL 4.335 sinkhorn-argmax acc 0.1685 mean maxP 0.216 (gap +0.048)
[evalp proxy_mice2_s4_ens3.npz] T=2.0: NLL 4.298 sinkhorn-argmax acc 0.1696 mean maxP 0.145 (gap -0.025)
[evalp proxy_mice2_s4_ens3.npz] T=3.0: NLL 4.576 sinkhorn-argmax acc 0.1630 mean maxP 0.076 (gap -0.087)
[evalp proxy_mice2_s4_ens3.npz] T=4.0: NLL 4.913 sinkhorn-argmax acc 0.1568 mean maxP 0.046 (gap -0.111)
[evalp proxy_mice2_s4_ens3.npz] NLL-best T=2.0 | hung: acc 0.1623 OCF400 34.09±1.62 | argmax: acc 0.1696 OCF400 35.73±1.72 | mbr: acc 0.1550 OCF400 35.87±1.69 | mbr_hung: acc 0.1554 OCF400 34.12±1.63 | rawargmax: acc 0.1641 OCF400 35.06±1.68
   fit_delta: best delta [0.25, 1.0, -0.06] mixLL -131.1244 (vs zero -131.1636), 107 evals
   mice2 t3 ens3_blind round 0: top1 0.1219
   mice2 t3 ens3_blind round 1: top1 0.1467
   mice2 t3 ens3_blind round 2: top1 0.1445
   mice2 t3 ens3_blind round 3: top1 0.1467
   mice2 t3 ens3_blind round 4: top1 0.1467
   mice2 t3 ens3_blind round 5: top1 0.1470
   mice2 t3 ens3_blind round 6: top1 0.1470
[final proxy mice2 s4 ens3] delta [0.25, 1.0, -0.06] | init top1 0.1219 sk1.5 0.1386 nll1.5 4.5873 | final top1 0.1470 sk1.0 0.1492 nll1.0 4.8830 sk1.5 0.1467 nll1.5 4.4441 sk2.0 0.1496 nll2.0 4.4615 hung 0.1405 | hist [0.1219, 0.1467, 0.1445, 0.1467, 0.1467, 0.147, 0.147] (572s)
[comb mice2 s4 ens3] b5: top1 0.1641 sk1.5 0.1685 nll1.5 4.3350 sk2.0 0.1696 nll2.0 4.2976 sk3.0 0.1630 nll3.0 4.5762
[comb mice2 s4 ens3] w4: top1 0.1470 sk1.5 0.1467 nll1.5 4.4441 sk2.0 0.1496 nll2.0 4.4615 sk3.0 0.1459 nll3.0 4.7808
[comb mice2 s4 ens3] mean(b5,w4): top1 0.1714 sk1.5 0.1790 nll1.5 4.2007 sk2.0 0.1776 nll2.0 4.2535 sk3.0 0.1703 nll3.0 4.6102
[comb mice2 s4 ens3] b5 init: top1 0.1390 sk1.5 0.1608 nll1.5 4.4342 sk2.0 0.1572 nll2.0 4.6002 sk3.0 0.1499 nll3.0 5.0276
[comb mice2 s4 ens3] w4 init: top1 0.1219 sk1.5 0.1386 nll1.5 4.5873 sk2.0 0.1412 nll2.0 4.7606 sk3.0 0.1288 nll3.0 5.1836
[comb mice2 s4 ens3] mean init: top1 0.1405 sk1.5 0.1627 nll1.5 4.4099 sk2.0 0.1630 nll2.0 4.6153 sk3.0 0.1568 nll3.0 5.0713
   fit_delta: best delta [-0.25, 1.75, 0.04] mixLL -242.5565 (vs zero -242.9065), 105 evals
[final real mice1 s5 ens3 view w4] delta (dx,dy,logscale) [-0.25, 1.75, 0.04] | init argmax == final argmax 0.659 (543s)
   fit_delta: best delta [-1.0, 1.75, 0.04] mixLL -134.8607 (vs zero -134.9464), 102 evals
[final real mice2 s5 ens3 view w4] delta (dx,dy,logscale) [-1.0, 1.75, 0.04] | init argmax == final argmax 0.457 (433s)
[evalp proxy_mice1_s4_ens3_2v.npz] T=1.0: NLL 2.728 sinkhorn-argmax acc 0.4632 mean maxP 0.604 (gap +0.141)
[evalp proxy_mice1_s4_ens3_2v.npz] T=1.5: NLL 2.361 sinkhorn-argmax acc 0.4643 mean maxP 0.496 (gap +0.032)
[evalp proxy_mice1_s4_ens3_2v.npz] T=2.0: NLL 2.343 sinkhorn-argmax acc 0.4582 mean maxP 0.407 (gap -0.051)
[evalp proxy_mice1_s4_ens3_2v.npz] T=3.0: NLL 2.632 sinkhorn-argmax acc 0.4505 mean maxP 0.278 (gap -0.173)
[evalp proxy_mice1_s4_ens3_2v.npz] T=4.0: NLL 3.028 sinkhorn-argmax acc 0.4440 mean maxP 0.195 (gap -0.249)
[evalp proxy_mice1_s4_ens3_2v.npz] NLL-best T=2.0 | hung: acc 0.4410 OCF400 58.48±1.98 | argmax: acc 0.4582 OCF400 60.50±1.99 | mbr: acc 0.4563 OCF400 59.91±1.98 | mbr_hung: acc 0.4461 OCF400 60.14±1.96 | rawargmax: acc 0.4363 OCF400 58.70±1.98
[evalp proxy_mice2_s4_ens3_2v.npz] T=1.0: NLL 4.564 sinkhorn-argmax acc 0.1823 mean maxP 0.308 (gap +0.126)
[evalp proxy_mice2_s4_ens3_2v.npz] T=1.5: NLL 4.201 sinkhorn-argmax acc 0.1790 mean maxP 0.189 (gap +0.010)
[evalp proxy_mice2_s4_ens3_2v.npz] T=2.0: NLL 4.254 sinkhorn-argmax acc 0.1776 mean maxP 0.124 (gap -0.054)
[evalp proxy_mice2_s4_ens3_2v.npz] T=3.0: NLL 4.610 sinkhorn-argmax acc 0.1703 mean maxP 0.064 (gap -0.107)
[evalp proxy_mice2_s4_ens3_2v.npz] T=4.0: NLL 4.975 sinkhorn-argmax acc 0.1648 mean maxP 0.039 (gap -0.126)
[final combine mice1 s5 ens3] delta [0.0, 1.75, 0.04] / w4 [-0.25, 1.75, 0.04] | T 1.5 mean maxP 0.536 | unique glyphs: argmax 2357 mbr 2350 | argmax==mbr 0.953 | init argmax == final argmax 0.672 (50s)
[final combine mice2 s5 ens3] delta [-1.0, 1.75, 0.04] / w4 [-1.0, 1.75, 0.04] | T 1.5 mean maxP 0.222 | unique glyphs: argmax 2014 mbr 1923 | argmax==mbr 0.811 | init argmax == final argmax 0.489 (43s)
[evalp proxy_mice2_s4_ens3_2v.npz] NLL-best T=1.5 | hung: acc 0.1681 OCF400 34.99±1.66 | argmax: acc 0.1790 OCF400 37.28±1.74 | mbr: acc 0.1732 OCF400 37.60±1.72 | mbr_hung: acc 0.1667 OCF400 35.93±1.68 | rawargmax: acc 0.1714 OCF400 34.95±1.68
[e4 mice1 ens3] source residual cross-products (mean over chars, dims), sessions 1-3:
[[0.2477 0.0048 0.0021]
 [0.0048 0.2475 0.003 ]
 [0.0021 0.003  0.2474]]
   noise/4 per session [0.2441, 0.2429, 0.2441]
[e4 mice1 ens3] positions (dx,dy) sessions 1-3 + target(label-free): [[-3.12, 0.46], [-0.46, 1.82], [3.58, -2.28], [2.5, -0.25]]; pairwise px distances 12 3.0 13 7.2 23 5.8 | to target [5.7, 3.6, 2.3]
[e4 mice1 ens3] ORACLE DIAGNOSTIC cross-product of the labelled target residual with source residual k: [0.0035, 0.0064, 0.0065]
[e4 mice1 ens3] exchangeable (current recipe): top1 0.3792 sk1.5 0.4181 nll1.5 2.5511
[e4 mice1 ens3] time kernel rho=0.8 (target-nearest session weight 1): top1 0.3741 sk1.5 0.4229 nll1.5 2.5607
[e4 mice1 ens3] time kernel rho=0.6 (target-nearest session weight 1): top1 0.3723 sk1.5 0.4174 nll1.5 2.5823
[e4 mice1 ens3] time kernel rho=0.4 (target-nearest session weight 1): top1 0.3664 sk1.5 0.4123 nll1.5 2.6102
[e4 mice1 ens3] position kernel ell=3.0px: top1 0.3690 sk1.5 0.4167 nll1.5 2.6079  (kt [0.17, 0.48, 0.74])
[e4 mice1 ens3] position kernel ell=6.0px: top1 0.3752 sk1.5 0.4225 nll1.5 2.5597  (kt [0.64, 0.83, 0.93])
[e4 mice1 ens3] position kernel ell=12.0px: top1 0.3774 sk1.5 0.4210 nll1.5 2.5519  (kt [0.89, 0.96, 0.98])
[e4 mice1 ens3] learned per-unit leave-one-source-out slope: median 0.023 (10-90% -0.004-0.065); per held-out session medians [0.023, 0.026, 0.016]
[e4 mice1 ens3] per-unit learned slope (extrapolated to 3 sources) * rbar: top1 0.3803 sk1.5 0.4247 nll1.5 2.5540
[e4 mice1 ens3]    held-out source 1: median per-unit weights of sources [2, 3] = [0.016, 0.005]
[e4 mice1 ens3]    held-out source 2: median per-unit weights of sources [1, 3] = [0.016, 0.011]
[e4 mice1 ens3]    held-out source 3: median per-unit weights of sources [1, 2] = [0.005, 0.011]
[e4 mice2 ens3] source residual cross-products (mean over chars, dims), sessions 1-3:
[[0.2449 0.0031 0.0049]
 [0.0031 0.2475 0.0056]
 [0.0049 0.0056 0.2449]]
   noise/4 per session [0.2428, 0.2446, 0.2434]
[e4 mice2 ens3] positions (dx,dy) sessions 1-3 + target(label-free): [[0.79, -2.25], [-1.16, 2.69], [0.36, -0.44], [0.25, 1.25]]; pairwise px distances 12 5.3 13 1.9 23 3.5 | to target [3.5, 2.0, 1.7]
[e4 mice2 ens3] ORACLE DIAGNOSTIC cross-product of the labelled target residual with source residual k: [0.0047, 0.0066, 0.0059]
[e4 mice2 ens3] exchangeable (current recipe): top1 0.1383 sk1.5 0.1616 nll1.5 4.4341
[e4 mice2 ens3] time kernel rho=0.8 (target-nearest session weight 1): top1 0.1383 sk1.5 0.1583 nll1.5 4.4439
[e4 mice2 ens3] time kernel rho=0.6 (target-nearest session weight 1): top1 0.1332 sk1.5 0.1579 nll1.5 4.4660
[e4 mice2 ens3] time kernel rho=0.4 (target-nearest session weight 1): top1 0.1325 sk1.5 0.1536 nll1.5 4.4936
[e4 mice2 ens3] position kernel ell=3.0px: top1 0.1357 sk1.5 0.1587 nll1.5 4.4525  (kt [0.5, 0.8, 0.85])
[e4 mice2 ens3] position kernel ell=6.0px: top1 0.1379 sk1.5 0.1601 nll1.5 4.4362  (kt [0.84, 0.95, 0.96])
[e4 mice2 ens3] position kernel ell=12.0px: top1 0.1394 sk1.5 0.1608 nll1.5 4.4344  (kt [0.96, 0.99, 0.99])
[e4 mice2 ens3] learned per-unit leave-one-source-out slope: median 0.030 (10-90% -0.003-0.087); per held-out session medians [0.029, 0.028, 0.033]
[e4 mice2 ens3] per-unit learned slope (extrapolated to 3 sources) * rbar: top1 0.1336 sk1.5 0.1652 nll1.5 4.4514
[e4 mice2 ens3]    held-out source 1: median per-unit weights of sources [2, 3] = [0.01, 0.014]
[e4 mice2 ens3]    held-out source 2: median per-unit weights of sources [1, 3] = [0.011, 0.018]
[e4 mice2 ens3]    held-out source 3: median per-unit weights of sources [1, 2] = [0.014, 0.018]
[e2 mice1 s4 in1] delta [2.25, -0.25, 0.04] mean G 0.047
   t2b-clean round 0: top1 0.3570
   t2b-clean round 1: top1 0.3763
   t2b-clean round 2: top1 0.3908
   t2b-clean round 3: top1 0.3959
   t2b-clean round 4: top1 0.3967
   t2b-clean round 5: top1 0.3959
   t2b-clean round 6: top1 0.3956
   t2b-clean round 7: top1 0.3967
   t2b-clean round 8: top1 0.3959
   t2b-clean round 9: top1 0.3970
      t2b-clean A-weights median over units [-0.06, 0.043, 0.064] mean|c| [0.123, 0.141, 0.127]
   t2b-clean round 10: top1 0.3974
[e2 mice1 in1 t2b-recipe, clean ingredients] hist [0.357, 0.3763, 0.3908, 0.3959, 0.3967, 0.3959, 0.3956, 0.3967, 0.3959, 0.397, 0.3974] | top1 0.3974 sk1.0 0.4025 nll1.0 3.3436 sk1.5 0.4079 nll1.5 2.7511 sk2.0 0.4145 nll2.0 2.6153 sk3.0 0.4152 nll3.0 2.7806 hung 0.3825 (337s)
[e2 mice2 s4 in1] delta [-0.25, 1.25, -0.04] mean G 0.062
   t2b-clean round 0: top1 0.1299
   t2b-clean round 1: top1 0.1477
   t2b-clean round 2: top1 0.1525
   t2b-clean round 3: top1 0.1532
   t2b-clean round 4: top1 0.1528
      t2b-clean A-weights median over units [-0.02, 0.021, -0.011] mean|c| [0.072, 0.081, 0.068]
   t2b-clean round 5: top1 0.1536
[e2 mice2 in1 t2b-recipe, clean ingredients] hist [0.1299, 0.1477, 0.1525, 0.1532, 0.1528, 0.1536] | top1 0.1536 sk1.0 0.1587 nll1.0 4.7314 sk1.5 0.1616 nll1.5 4.3595 sk2.0 0.1627 nll2.0 4.4193 sk3.0 0.1572 nll3.0 4.7849 hung 0.1477 (169s)
[e4 mice1 ens3] delta offset [0, 0, 0]: label-free mixLL -304.9235 | labelled top1 (shared readout, encoder only) 0.3424
[e4 mice1 ens3] delta offset [0.5, 0, 0]: label-free mixLL -304.9641 | labelled top1 (shared readout, encoder only) 0.3410
[e4 mice1 ens3] delta offset [-0.5, 0, 0]: label-free mixLL -304.9427 | labelled top1 (shared readout, encoder only) 0.3370
[e4 mice1 ens3] delta offset [0, 0.5, 0]: label-free mixLL -304.9533 | labelled top1 (shared readout, encoder only) 0.3410
[e4 mice1 ens3] delta offset [0, -0.5, 0]: label-free mixLL -304.9474 | labelled top1 (shared readout, encoder only) 0.3319
[e4 mice1 ens3] delta offset [1, 0, 0]: label-free mixLL -305.0683 | labelled top1 (shared readout, encoder only) 0.3297
[e4 mice1 ens3] delta offset [-1, 0, 0]: label-free mixLL -305.0169 | labelled top1 (shared readout, encoder only) 0.3290
[e4 mice1 ens3] delta offset [0, 1, 0]: label-free mixLL -305.0580 | labelled top1 (shared readout, encoder only) 0.3279
[e4 mice1 ens3] delta offset [0, -1, 0]: label-free mixLL -305.0283 | labelled top1 (shared readout, encoder only) 0.3133
[e4 mice1 ens3] delta offset [0, 0, 0.04]: label-free mixLL -304.9828 | labelled top1 (shared readout, encoder only) 0.3344
[e4 mice1 ens3] delta offset [0, 0, -0.04]: label-free mixLL -304.9986 | labelled top1 (shared readout, encoder only) 0.3355
[e4 mice1 ens3] delta offset [0, 0, 0.08]: label-free mixLL -305.1421 | labelled top1 (shared readout, encoder only) 0.3202
[e4 mice1 ens3] delta offset [0, 0, -0.08]: label-free mixLL -305.2057 | labelled top1 (shared readout, encoder only) 0.3279
[e4 mice1 ens3] label-free optimum offset [0, 0, 0] (top1 0.3424); labelled optimum offset [0, 0, 0] (top1 0.3424)
[e4 mice2 ens3] delta offset [0, 0, 0]: label-free mixLL -167.4199 | labelled top1 (shared readout, encoder only) 0.1059
[e4 mice2 ens3] delta offset [0.5, 0, 0]: label-free mixLL -167.4280 | labelled top1 (shared readout, encoder only) 0.1077
[e4 mice2 ens3] delta offset [-0.5, 0, 0]: label-free mixLL -167.4231 | labelled top1 (shared readout, encoder only) 0.1066
[e4 mice2 ens3] delta offset [0, 0.5, 0]: label-free mixLL -167.4252 | labelled top1 (shared readout, encoder only) 0.1015
[e4 mice2 ens3] delta offset [0, -0.5, 0]: label-free mixLL -167.4212 | labelled top1 (shared readout, encoder only) 0.1063
[e4 mice2 ens3] delta offset [1, 0, 0]: label-free mixLL -167.4448 | labelled top1 (shared readout, encoder only) 0.1077
[e4 mice2 ens3] delta offset [-1, 0, 0]: label-free mixLL -167.4369 | labelled top1 (shared readout, encoder only) 0.1004
[e4 mice2 ens3] delta offset [0, 1, 0]: label-free mixLL -167.4379 | labelled top1 (shared readout, encoder only) 0.0983
[e4 mice2 ens3] delta offset [0, -1, 0]: label-free mixLL -167.4302 | labelled top1 (shared readout, encoder only) 0.1052
[e4 mice2 ens3] delta offset [0, 0, 0.04]: label-free mixLL -167.4331 | labelled top1 (shared readout, encoder only) 0.1095
[e4 mice2 ens3] delta offset [0, 0, -0.04]: label-free mixLL -167.4401 | labelled top1 (shared readout, encoder only) 0.0993
[e4 mice2 ens3] delta offset [0, 0, 0.08]: label-free mixLL -167.4746 | labelled top1 (shared readout, encoder only) 0.1084
[e4 mice2 ens3] delta offset [0, 0, -0.08]: label-free mixLL -167.4973 | labelled top1 (shared readout, encoder only) 0.0950
[e4 mice2 ens3] label-free optimum offset [0, 0, 0] (top1 0.1059); labelled optimum offset [0, 0, 0.04] (top1 0.1095)
[final real mice2 s5 ens3 view b5] delta (dx,dy,logscale) [-1.0, 1.75, 0.04] | init argmax == final argmax 0.465 (202s)
[final real mice2 s5 ens3 view w4] delta (dx,dy,logscale) [-1.0, 1.75, 0.04] | init argmax == final argmax 0.457 (205s)
[final combine mice2 s5 ens3] delta [-1.0, 1.75, 0.04] / w4 [-1.0, 1.75, 0.04] | T 1.5 mean maxP 0.222 | unique glyphs: argmax 2014 mbr 1923 | argmax==mbr 0.811 | init argmax == final argmax 0.489 (43s)
   fit_delta: best delta [2.5, -0.25, 0.04] mixLL -303.6948 (vs zero -305.0315), 106 evals
   prep_big mice1 t3 gpu_blind: 4/8 models (440s)
   prep_big mice1 t3 gpu_blind: 8/8 models (649s)
   mice1 t3 gpu_blind round 0: top1 0.4360
   mice1 t3 gpu_blind round 1: top1 0.4582
   mice1 t3 gpu_blind round 2: top1 0.4669
   mice1 t3 gpu_blind round 3: top1 0.4662
   mice1 t3 gpu_blind round 4: top1 0.4709
   mice1 t3 gpu_blind round 5: top1 0.4727
   mice1 t3 gpu_blind round 6: top1 0.4734
[final proxy mice1 s4 gpu] delta [2.5, -0.25, 0.04] | init top1 0.4360 sk1.5 0.4884 nll1.5 2.2206 | final top1 0.4734 sk1.0 0.4949 nll1.0 2.6863 sk1.5 0.4934 nll1.5 2.2514 sk2.0 0.4931 nll2.0 2.1811 hung 0.4800 | hist [0.436, 0.4582, 0.4669, 0.4662, 0.4709, 0.4727, 0.4734] (920s)
   mice1 t3 gpu_blind round 0: top1 0.4320
   mice1 t3 gpu_blind round 1: top1 0.4501
   mice1 t3 gpu_blind round 2: top1 0.4607
   mice1 t3 gpu_blind round 3: top1 0.4629
   mice1 t3 gpu_blind round 4: top1 0.4662
   mice1 t3 gpu_blind round 5: top1 0.4640
   mice1 t3 gpu_blind round 6: top1 0.4632
[final proxy mice1 s4 gpu] delta [2.5, -0.25, 0.04] | init top1 0.4320 sk1.5 0.4778 nll1.5 2.2756 | final top1 0.4632 sk1.0 0.4913 nll1.0 2.5517 sk1.5 0.4971 nll1.5 2.2187 sk2.0 0.4956 nll2.0 2.2145 hung 0.4745 | hist [0.432, 0.4501, 0.4607, 0.4629, 0.4662, 0.464, 0.4632] (271s)

## STREAM T2D (continuation after restart) — q8.sh: comb mice1 gpu, mice2 gpu proxy (b5,w4,comb), real gpu both mice
   fit_delta: best delta [-1.0, 1.25, -0.04] mixLL -167.1523 (vs zero -167.2604), 104 evals
   prep_big mice2 t3 gpu_blind: 4/8 models (241s)
   prep_big mice2 t3 gpu_blind: 8/8 models (357s)
   mice2 t3 gpu_blind round 0: top1 0.1674
   mice2 t3 gpu_blind round 1: top1 0.1827
   mice2 t3 gpu_blind round 2: top1 0.1900
   mice2 t3 gpu_blind round 3: top1 0.1896
   mice2 t3 gpu_blind round 4: top1 0.1896
   mice2 t3 gpu_blind round 5: top1 0.1900
   mice2 t3 gpu_blind round 6: top1 0.1889
[final proxy mice2 s4 gpu] delta [-1.0, 1.25, -0.04] | init top1 0.1674 sk1.5 0.1983 nll1.5 4.1960 | final top1 0.1889 sk1.0 0.1958 nll1.0 4.6019 sk1.5 0.1925 nll1.5 4.1135 sk2.0 0.1991 nll2.0 4.1043 hung 0.1790 | hist [0.1674, 0.1827, 0.19, 0.1896, 0.1896, 0.19, 0.1889] (504s)
   mice2 t3 gpu_blind round 0: top1 0.1481
   mice2 t3 gpu_blind round 1: top1 0.1652
   mice2 t3 gpu_blind round 2: top1 0.1718
   mice2 t3 gpu_blind round 3: top1 0.1692
   mice2 t3 gpu_blind round 4: top1 0.1707
   mice2 t3 gpu_blind round 5: top1 0.1696
   mice2 t3 gpu_blind round 6: top1 0.1703
[final proxy mice2 s4 gpu] delta [-1.0, 1.25, -0.04] | init top1 0.1481 sk1.5 0.1732 nll1.5 4.3268 | final top1 0.1703 sk1.0 0.1794 nll1.0 4.5405 sk1.5 0.1812 nll1.5 4.1835 sk2.0 0.1812 nll2.0 4.2411 hung 0.1670 | hist [0.1481, 0.1652, 0.1718, 0.1692, 0.1707, 0.1696, 0.1703] (126s)
[comb mice2 s4 gpu] b5: top1 0.1889 sk1.5 0.1925 nll1.5 4.1135 sk2.0 0.1991 nll2.0 4.1043 sk3.0 0.1940 nll3.0 4.4167
[comb mice2 s4 gpu] w4: top1 0.1703 sk1.5 0.1812 nll1.5 4.1835 sk2.0 0.1812 nll2.0 4.2411 sk3.0 0.1787 nll3.0 4.6067
[comb mice2 s4 gpu] mean(b5,w4): top1 0.2012 sk1.5 0.2103 nll1.5 3.9746 sk2.0 0.2096 nll2.0 4.0549 sk3.0 0.2067 nll3.0 4.4467
[comb mice2 s4 gpu] b5 init: top1 0.1674 sk1.5 0.1983 nll1.5 4.1960 sk2.0 0.1947 nll2.0 4.3656 sk3.0 0.1834 nll3.0 4.8146
[comb mice2 s4 gpu] w4 init: top1 0.1481 sk1.5 0.1732 nll1.5 4.3268 sk2.0 0.1707 nll2.0 4.5035 sk3.0 0.1627 nll3.0 4.9516
[comb mice2 s4 gpu] mean init: top1 0.1696 sk1.5 0.1991 nll1.5 4.1699 sk2.0 0.1951 nll2.0 4.3740 sk3.0 0.1900 nll3.0 4.8503
[dec mice2 gpu] T=1.0: NLL 4.284 sk-argmax acc 0.2103 mean maxP 0.325
[dec mice2 gpu] T=1.5: NLL 3.975 sk-argmax acc 0.2103 mean maxP 0.204
[dec mice2 gpu] T=2.0: NLL 4.055 sk-argmax acc 0.2096 mean maxP 0.136
[dec mice2 gpu] T=2.5: NLL 4.240 sk-argmax acc 0.2082 mean maxP 0.096
[dec mice2 gpu] T=3.0: NLL 4.447 sk-argmax acc 0.2067 mean maxP 0.071
[dec mice2 ens3] T=1.0: NLL 4.564 sk-argmax acc 0.1823 mean maxP 0.308
[dec mice2 ens3] T=1.5: NLL 4.201 sk-argmax acc 0.1790 mean maxP 0.189
[dec mice2 ens3] T=2.0: NLL 4.254 sk-argmax acc 0.1776 mean maxP 0.124
[dec mice2 ens3] T=2.5: NLL 4.419 sk-argmax acc 0.1739 mean maxP 0.087
[dec mice2 ens3] T=3.0: NLL 4.610 sk-argmax acc 0.1703 mean maxP 0.064
[dec mice2 b75] T=1.0: NLL 4.280 sk-argmax acc 0.2103 mean maxP 0.318
[dec mice2 b75] T=1.5: NLL 3.988 sk-argmax acc 0.2078 mean maxP 0.198
[dec mice2 b75] T=2.0: NLL 4.076 sk-argmax acc 0.2089 mean maxP 0.132
[dec mice2 b75] T=2.5: NLL 4.265 sk-argmax acc 0.2074 mean maxP 0.093
[dec mice2 b75] T=3.0: NLL 4.473 sk-argmax acc 0.2063 mean maxP 0.069
[dec mice2 b50] T=1.0: NLL 4.324 sk-argmax acc 0.2063 mean maxP 0.313
[dec mice2 b50] T=1.5: NLL 4.030 sk-argmax acc 0.2063 mean maxP 0.193
[dec mice2 b50] T=2.0: NLL 4.116 sk-argmax acc 0.2027 mean maxP 0.128
[dec mice2 b50] T=2.5: NLL 4.303 sk-argmax acc 0.2005 mean maxP 0.090
[dec mice2 b50] T=3.0: NLL 4.509 sk-argmax acc 0.2001 mean maxP 0.067
T2D q10: WR 0/0.1 with gpu encoders (proxy b5, files proxy_*_gpu_wr*.npz); mice2 dx sensitivity fit+-0.75 (proxy_mice2_s4_gpu_d*.npz)
T2D: deleted re-creatable e2/e3 intermediates cache/LL_*_in1_*, prep_*_in1, prep_*_cf1, cnnG (disk)
   fit_delta: best delta [0.5, 1.5, 0.0] mixLL -304.1265 (vs zero -304.6578), 94 evals
   prep_big mice1 t4 gpu_real: 4/12 models (449s)
   prep_big mice1 t4 gpu_real: 8/12 models (651s)
   prep_big mice1 t4 gpu_real: 12/12 models (847s)
[final real mice1 s5 gpu view b5] delta (dx,dy,logscale) [0.5, 1.5, 0.0] | init argmax == final argmax 0.674 (1080s)
