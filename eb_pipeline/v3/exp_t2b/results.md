[shift1 mice1 s5] encoder-only cross-fitted templates; rows: dy, cols: dx = -3..3
[shift1 mice1 s5] encoder-only cross-fitted templates; rows: dy, cols: dx = -3..3
  mixLL (relative to (0,0))
     -6.383   -4.067   -2.697   -2.285   -2.601   -3.746   -5.659
     -5.280   -2.936   -1.556   -1.126   -1.467   -2.572   -4.415
     -4.532   -2.196   -0.810   -0.334   -0.673   -1.747   -3.543
     -4.219   -1.899   -0.509    0.000   -0.294   -1.372   -3.182
     -4.433   -2.080   -0.673   -0.180   -0.509   -1.660   -3.571
     -5.122   -2.777   -1.345   -0.899   -1.391   -2.694   -4.714
     -6.211   -3.931   -2.537   -2.153   -2.782   -4.191   -6.357
   argmax mixLL: dx=0 dy=0
  skLL (relative to (0,0))
   -116.606  -42.671  -12.668   -4.935   -8.658  -24.564  -59.101
    -38.522  -13.732   -4.049   -1.650   -2.927   -9.602  -23.905
    -12.831   -4.686   -1.281   -0.334   -0.912   -3.309   -9.212
     -7.398   -2.866   -0.680    0.000   -0.379   -2.021   -5.411
     -7.780   -3.116   -0.904   -0.293   -0.822   -2.732   -6.556
    -11.513   -4.857   -1.886   -1.246   -2.292   -5.561  -12.026
    -19.815   -8.869   -3.975   -3.061   -5.205  -11.487  -23.434
   argmax skLL: dx=0 dy=0
  ref-agree(0,0 only)
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan    0.238      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
[shift1 mice2 s5] encoder-only cross-fitted templates; rows: dy, cols: dx = -3..3
[oracle mice1 s4] baseline top1 0.2162
   oracle[gain+dev+delta lam5e5]: held-out-char top1 0.3079 | held-out resid var / (noise var/4): median 1.015; baseline resid ratio 1.020
   oracle[gain+dev+delta lam1e5]: held-out-char top1 0.3006 | held-out resid var / (noise var/4): median 1.017; baseline resid ratio 1.020
   oracle[gain+dev+delta lam2e4]: held-out-char top1 0.2547 | held-out resid var / (noise var/4): median 1.027; baseline resid ratio 1.020
  mixLL (relative to (0,0))
     -3.120   -2.163   -1.550   -1.258   -1.367   -2.019   -3.183
     -2.241   -1.338   -0.793   -0.561   -0.741   -1.446   -2.633
     -1.686   -0.859   -0.352   -0.145   -0.374   -1.123   -2.362
     -1.553   -0.723   -0.200    0.000   -0.270   -1.105   -2.476
     -1.862   -0.938   -0.338   -0.139   -0.501   -1.504   -3.024
     -2.495   -1.487   -0.800   -0.613   -1.098   -2.208   -3.765
     -3.408   -2.328   -1.595   -1.420   -1.964   -3.099   -4.718
   argmax mixLL: dx=0 dy=0
  skLL (relative to (0,0))
    -57.992  -21.148   -6.235   -2.315   -3.472   -9.589  -23.104
    -17.530   -6.148   -1.823   -0.773   -1.374   -4.135  -10.416
     -4.801   -1.708   -0.479   -0.158   -0.594   -2.341   -6.190
     -2.598   -1.001   -0.223    0.000   -0.478   -2.290   -6.210
     -3.403   -1.406   -0.441   -0.198   -0.885   -3.404   -8.936
     -6.474   -2.861   -1.222   -0.915   -2.168   -6.453  -15.520
    -12.918   -6.011   -2.869   -2.417   -4.918  -12.627  -27.700
   argmax skLL: dx=0 dy=0
  ref-agree(0,0 only)
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan    0.164      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
        nan      nan      nan      nan      nan      nan      nan
   oracle[gain+delta lam1e5]: held-out-char top1 0.2918 | held-out resid var / (noise var/4): median 1.018; baseline resid ratio 1.020
   oracle[fullmap(ridge 300)+delta lam1e5]: held-out-char top1 0.2515 | held-out resid var / (noise var/4): median 1.019; baseline resid ratio 1.020
[shift1 mice1 s4] encoder-only cross-fitted templates; rows: dy, cols: dx = -3..3
[errdiag mice1 s4] baseline a_sw=0.3: top1 0.2089  (no tpost: 0.2082)
[errdiag mice1 s4] baseline a_sw=0.5: top1 0.2162  (no tpost: 0.2147)
[errdiag mice1 s4] baseline a_sw=0.7: top1 0.2162  (no tpost: 0.2165)
[errdiag mice1 s4] baseline a_sw=0.9: top1 0.2151  (no tpost: 0.2151)
[errdiag mice1 s4] baseline a_sw=1.0: top1 0.2147  (no tpost: 0.2147)
   whitened error cov (x4; =1 for pure trial noise) eigenvalues: max 3.22, top10 [3.22, 3.08, 2.91, 2.83, 2.73, 2.55, 2.5, 2.48, 2.42, 2.37], median 0.878, min 0.192, trace/D 0.992
   whitened template (signal) cov eigenvalues: top10 [1.606, 1.239, 0.494, 0.451, 0.398, 0.265, 0.251, 0.214, 0.15, 0.138], median 0.0004, sum 7.01
   error var (x4) along top-20 signal directions: [1.77, 1.67, 1.43, 1.77, 1.47, 1.39, 1.43, 1.38, 1.42, 1.31, 1.34, 1.31, 1.22, 1.32, 1.34, 1.41, 1.32, 1.18, 1.28, 1.3]
   LDA-basis slopes b (top-10 signal dirs) [1.02, 0.99, 0.97, 0.99, 1.0, 0.99, 0.9, 1.0, 0.94, 0.95] ; signal var there [6.123, 4.882, 2.281, 1.728, 1.611, 1.257, 1.076, 0.975, 0.72, 0.679] ; resid var [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.99, 1.0, 1.0, 1.0]; median b 0.39
  mixLL (relative to (0,0))
     -7.018   -4.355   -2.720   -2.079   -2.349   -3.578   -5.682
     -5.787   -3.121   -1.507   -0.906   -1.211   -2.425   -4.448
     -4.989   -2.375   -0.786   -0.198   -0.543   -1.720   -3.682
     -4.698   -2.113   -0.565    0.000   -0.330   -1.522   -3.470
     -4.969   -2.380   -0.816   -0.276   -0.679   -1.985   -4.048
     -5.716   -3.137   -1.567   -1.047   -1.607   -3.055   -5.259
     -6.908   -4.360   -2.813   -2.338   -3.013   -4.577   -6.952
   argmax mixLL: dx=0 dy=0
  skLL (relative to (0,0))
   -164.421  -59.896  -17.205   -5.861  -10.802  -32.598  -79.287
    -53.351  -18.912   -5.191   -1.705   -3.669  -12.313  -31.687
    -16.779   -5.987   -1.485   -0.227   -0.950   -4.309  -12.168
     -9.117   -3.483   -0.819    0.000   -0.482   -2.532   -6.889
     -9.880   -3.933   -1.163   -0.411   -1.080   -3.477   -8.425
    -15.525   -6.468   -2.422   -1.485   -2.764   -7.041  -15.813
    -27.552  -12.126   -5.080   -3.523   -6.192  -14.694  -31.333
   argmax skLL: dx=0 dy=0
  top1
      0.021    0.039    0.052    0.066    0.075    0.063    0.045
      0.033    0.050    0.081    0.105    0.108    0.092    0.061
      0.040    0.068    0.112    0.145    0.143    0.104    0.071
      0.050    0.087    0.129    0.162    0.166    0.126    0.078
      0.048    0.088    0.127    0.148    0.140    0.111    0.070
      0.044    0.073    0.102    0.119    0.110    0.079    0.053
      0.037    0.053    0.078    0.084    0.072    0.056    0.040
   argmax top1: dx=1 dy=0
  trueLL-meanLL (relative to (0,0))
     -0.825   -0.392    0.121    0.957    2.193    3.660    5.098
     -1.324   -0.689   -0.031    0.803    1.860    3.037    4.164
     -1.800   -1.034   -0.305    0.471    1.322    2.189    2.975
     -2.230   -1.418   -0.687    0.000    0.653    1.238    1.703
     -2.724   -1.915   -1.216   -0.618   -0.121    0.249    0.469
     -3.388   -2.596   -1.932   -1.401   -1.010   -0.779   -0.714
     -4.254   -3.479   -2.842   -2.361   -2.045   -1.907   -1.940
   argmax trueLL-meanLL: dx=3 dy=-3
  sk-top1
      0.031    0.046    0.066    0.079    0.078    0.076    0.067
      0.051    0.072    0.103    0.122    0.127    0.110    0.091
      0.071    0.101    0.141    0.161    0.169    0.146    0.116
      0.083    0.119    0.155    0.179    0.181    0.160    0.127
      0.078    0.111    0.150    0.164    0.162    0.138    0.106
      0.064    0.084    0.117    0.131    0.120    0.103    0.080
      0.045    0.064    0.088    0.095    0.087    0.065    0.056
   argmax sk-top1: dx=1 dy=0
   ORACLE (true labels, cross-fitted over chars) top1: fullcov 0.1547, fullcov+slopeW 0.1798, eig-slope 0.1339, sigbasis-slope 0.1332
[shift1 mice2 s4] encoder-only cross-fitted templates; rows: dy, cols: dx = -3..3
  mixLL (relative to (0,0))
     -3.384   -2.355   -1.659   -1.325   -1.403   -2.030   -3.200
     -2.393   -1.420   -0.834   -0.565   -0.707   -1.370   -2.575
     -1.732   -0.874   -0.365   -0.142   -0.322   -1.014   -2.259
     -1.569   -0.726   -0.212    0.000   -0.216   -0.999   -2.372
     -1.910   -0.971   -0.365   -0.137   -0.440   -1.407   -2.941
     -2.567   -1.550   -0.854   -0.620   -1.051   -2.133   -3.708
     -3.505   -2.430   -1.680   -1.463   -1.966   -3.073   -4.701
   argmax mixLL: dx=0 dy=0
  skLL (relative to (0,0))
    -72.064  -26.370   -7.676   -2.608   -3.935  -11.474  -28.658
    -21.699   -7.579   -2.175   -0.802   -1.397   -4.530  -11.917
     -5.644   -1.964   -0.527   -0.138   -0.517   -2.238   -6.181
     -2.750   -1.047   -0.244    0.000   -0.411   -2.111   -5.860
     -3.850   -1.568   -0.522   -0.241   -0.848   -3.241   -8.599
     -8.240   -3.540   -1.479   -1.030   -2.189   -6.417  -15.518
    -17.563   -7.917   -3.532   -2.666   -5.079  -12.940  -28.709
   argmax skLL: dx=0 dy=0
  top1
      0.016    0.020    0.029    0.035    0.034    0.029    0.019
      0.022    0.029    0.043    0.049    0.047    0.039    0.025
      0.027    0.032    0.053    0.064    0.060    0.045    0.027
      0.032    0.043    0.064    0.073    0.070    0.047    0.031
      0.035    0.049    0.064    0.068    0.062    0.044    0.025
      0.027    0.032    0.051    0.056    0.047    0.031    0.022
      0.020    0.027    0.036    0.041    0.032    0.026    0.017
   argmax top1: dx=0 dy=0
  trueLL-meanLL (relative to (0,0))
     -1.347   -0.954   -0.783   -0.723   -0.705   -0.734   -0.839
     -0.941   -0.644   -0.485   -0.393   -0.347   -0.377   -0.513
     -0.623   -0.406   -0.262   -0.152   -0.081   -0.102   -0.244
     -0.444   -0.263   -0.122    0.000    0.079    0.054   -0.106
     -0.396   -0.218   -0.069    0.058    0.129    0.080   -0.120
     -0.449   -0.267   -0.111    0.011    0.059   -0.028   -0.278
     -0.591   -0.405   -0.244   -0.133   -0.115   -0.249   -0.553
   argmax trueLL-meanLL: dx=1 dy=1
  sk-top1
      0.022    0.024    0.031    0.042    0.044    0.039    0.028
      0.031    0.039    0.053    0.060    0.057    0.050    0.037
      0.038    0.051    0.071    0.079    0.072    0.061    0.047
      0.040    0.059    0.075    0.083    0.080    0.063    0.049
      0.041    0.056    0.075    0.083    0.077    0.055    0.042
      0.031    0.047    0.061    0.069    0.060    0.043    0.032
      0.023    0.031    0.046    0.053    0.043    0.031    0.023
   argmax sk-top1: dx=0 dy=0
[kap mice1 s4] a_sw=0.5 kappa=0: top1 0.2162  mixLL 8.501
[kap mice1 s4] a_sw=0.5 kappa=0.03: top1 0.2143  mixLL 7.367
[kap mice1 s4] a_sw=0.5 kappa=0.06: top1 0.2147  mixLL 6.501
[kap mice1 s4] a_sw=0.5 kappa=0.1: top1 0.2151  mixLL 5.612
[kap mice1 s4] a_sw=0.5 kappa=0.15: top1 0.2078  mixLL 4.776
[kap mice1 s4] a_sw=0.5 kappa=0.25: top1 0.1976  mixLL 3.624
[kap mice1 s4] a_sw=0.5 kappa=0.4: top1 0.1932  mixLL 2.554
[shift1 mice1 s2] encoder-only cross-fitted templates; rows: dy, cols: dx = -3..3
  mixLL (relative to (0,0))
     -6.299   -4.016   -2.670   -2.233   -2.547   -3.627   -5.533
     -5.090   -2.814   -1.522   -1.109   -1.442   -2.498   -4.280
     -4.227   -2.027   -0.764   -0.350   -0.686   -1.740   -3.493
     -3.847   -1.665   -0.421    0.000   -0.342   -1.427   -3.242
     -3.999   -1.791   -0.520   -0.141   -0.553   -1.743   -3.661
     -4.624   -2.418   -1.129   -0.805   -1.404   -2.747   -4.816
     -5.721   -3.565   -2.282   -2.026   -2.780   -4.259   -6.478
   argmax mixLL: dx=0 dy=0
  skLL (relative to (0,0))
   -152.441  -55.781  -16.168   -5.754   -9.901  -29.365  -72.460
    -48.802  -17.097   -4.813   -1.758   -3.426  -10.841  -27.958
    -14.430   -5.060   -1.318   -0.333   -0.923   -3.657  -10.209
     -7.233   -2.680   -0.608    0.000   -0.395   -2.041   -5.584
     -7.736   -2.930   -0.788   -0.259   -0.859   -2.961   -7.411
    -12.573   -5.025   -1.818   -1.207   -2.485   -6.559  -14.896
    -23.180   -9.968   -4.193   -3.190   -5.994  -14.330  -30.346
   argmax skLL: dx=0 dy=0
  top1
      0.016    0.027    0.039    0.041    0.040    0.031    0.020
      0.029    0.049    0.068    0.071    0.066    0.048    0.032
      0.053    0.078    0.099    0.106    0.091    0.073    0.047
      0.078    0.108    0.136    0.148    0.122    0.087    0.061
      0.080    0.121    0.161    0.162    0.136    0.095    0.059
      0.078    0.113    0.148    0.147    0.123    0.083    0.051
      0.064    0.090    0.124    0.119    0.095    0.064    0.048
   argmax top1: dx=0 dy=1
  trueLL-meanLL (relative to (0,0))
     -0.947   -1.214   -1.250   -0.884   -0.109    0.897    1.919
     -1.153   -1.072   -0.889   -0.489    0.147    0.921    1.697
     -1.174   -0.875   -0.575   -0.196    0.287    0.826    1.342
     -1.050   -0.660   -0.328    0.000    0.350    0.698    0.992
     -0.932   -0.537   -0.224    0.051    0.312    0.538    0.689
     -0.986   -0.622   -0.346   -0.119    0.087    0.248    0.322
     -1.305   -0.975   -0.740   -0.556   -0.395   -0.280   -0.255
   argmax trueLL-meanLL: dx=3 dy=-3
  sk-top1
      0.026    0.038    0.044    0.047    0.047    0.037    0.032
      0.042    0.057    0.066    0.070    0.069    0.053    0.043
      0.072    0.095    0.109    0.114    0.100    0.082    0.068
      0.110    0.134    0.156    0.160    0.139    0.114    0.082
      0.118    0.151    0.179    0.191    0.159    0.127    0.090
      0.116    0.148    0.173    0.175    0.149    0.111    0.072
      0.095    0.120    0.146    0.137    0.110    0.075    0.046
   argmax sk-top1: dx=0 dy=1
[sim mice1 s4] real data top1 0.2162
   perfect templates + Gaussian noise Sw/4: top1 true-cov LL 0.6081, shrunk-cov LL 0.5546
   + model error = sqrt(0.05) x (another char's centred template): top1 0.5222
   + model error = sqrt(0.12) x (another char's centred template): top1 0.4749
   + model error = sqrt(0.25) x (another char's centred template): top1 0.4068
   perfect templates + REAL noise sample (trial half-difference, cov Sw/4): top1 0.5247
[mveb mice1 s4] scalar-EB template top1 0.2162 | encoder only 0.1638 | pooled means only 0.0444
   whitened residual-signal cov eigenvalues (noise=1/trial): top12 [0.172, 0.149, 0.142, 0.136, 0.133, 0.129, 0.126, 0.126, 0.124, 0.124, 0.122, 0.122], #>1/12 = 64, #>0.02 = 247, min -0.150
   a_n=1.0 noise-scale c=1.0 kmax=670: top1 0.1423
   a_n=1.0 noise-scale c=1.0 kmax=100: top1 0.1408
   a_n=1.0 noise-scale c=1.0 kmax=40: top1 0.1477
   a_n=1.0 noise-scale c=0.5 kmax=670: top1 0.1095
   a_n=1.0 noise-scale c=0.5 kmax=100: top1 0.1150
   a_n=1.0 noise-scale c=0.5 kmax=40: top1 0.1299
   a_n=1.0 noise-scale c=2.0 kmax=670: top1 0.1772
   a_n=1.0 noise-scale c=2.0 kmax=100: top1 0.1739
   a_n=1.0 noise-scale c=2.0 kmax=40: top1 0.1670
   a_n=0.7 noise-scale c=1.0 kmax=670: top1 0.1463
   a_n=0.7 noise-scale c=1.0 kmax=100: top1 0.1485
   a_n=0.7 noise-scale c=1.0 kmax=40: top1 0.1601
   a_n=0.7 noise-scale c=0.5 kmax=670: top1 0.1161
   a_n=0.7 noise-scale c=0.5 kmax=100: top1 0.1277
   a_n=0.7 noise-scale c=0.5 kmax=40: top1 0.1390
   a_n=0.7 noise-scale c=2.0 kmax=670: top1 0.1801
   a_n=0.7 noise-scale c=2.0 kmax=100: top1 0.1790
   a_n=0.7 noise-scale c=2.0 kmax=40: top1 0.1783
[tmpl mice1 s4] mt_cf             : FEV(pooled src) 0.708 | enc-only top1 0.1638 | scalar-EB top1 0.2162
[tmpl mice1 s4] krr0              : FEV(pooled src) 0.596 | enc-only top1 0.0862 | scalar-EB top1 0.1277
[tmpl mice1 s4] krr               : FEV(pooled src) 0.641 | enc-only top1 0.0943 | scalar-EB top1 0.1467
[tmpl mice1 s4] cnn               : FEV(pooled src) 0.740 | enc-only top1 0.2267 | scalar-EB top1 0.2715
[tmpl mice1 s4] stack             : FEV(pooled src) 0.745 | enc-only top1 0.1638 | scalar-EB top1 0.2147
[tmpl mice1 s4] stack+mt          : FEV(pooled src) 0.748 | enc-only top1 0.1750 | scalar-EB top1 0.2278
[tmpl mice1 s4] cnn.6+mt.4        : FEV(pooled src) 0.765 | enc-only top1 0.2318 | scalar-EB top1 0.2678
[tmpl mice1 s4] cnn.4+krr.3+mt.3  : FEV(pooled src) 0.754 | enc-only top1 0.1838 | scalar-EB top1 0.2347
[shift1 mice2 s3] encoder-only cross-fitted templates; rows: dy, cols: dx = -3..3
[insamp mice1 s4] cross-fitted mt 0.1638 scalarEB 0.2147 | in-sample mt (5000/50000) 0.2100
   a_n=0.5 noise-scale c=1.0 kmax=670: top1 0.1496
   a_n=0.5 noise-scale c=1.0 kmax=100: top1 0.1561
   a_n=0.5 noise-scale c=1.0 kmax=40: top1 0.1652
   a_n=0.5 noise-scale c=0.5 kmax=670: top1 0.1175
   a_n=0.5 noise-scale c=0.5 kmax=100: top1 0.1303
   a_n=0.5 noise-scale c=0.5 kmax=40: top1 0.1383
   a_n=0.5 noise-scale c=2.0 kmax=670: top1 0.1820
   a_n=0.5 noise-scale c=2.0 kmax=100: top1 0.1856
   a_n=0.5 noise-scale c=2.0 kmax=40: top1 0.1801
   in-sample mt lam1=5000 lam2=20000: top1 0.2085
   [senc mice1 s4] iter 0: session shifts (dx,dy) [[-0.36, -0.06], [0.25, 0.48], [0.11, -0.43]] | -wSSE best/at0 per session [[-541.793, -541.793], [-536.571, -536.641], [-540.39, -540.39]]
  mixLL (relative to (0,0))
     -3.970   -2.773   -1.936   -1.479   -1.484   -2.090   -3.259
     -2.903   -1.746   -0.997   -0.633   -0.751   -1.436   -2.661
     -2.176   -1.103   -0.442   -0.150   -0.348   -1.109   -2.410
     -1.927   -0.893   -0.248    0.000   -0.268   -1.154   -2.628
     -2.227   -1.122   -0.423   -0.197   -0.585   -1.660   -3.276
     -2.977   -1.780   -0.999   -0.792   -1.298   -2.469   -4.164
     -4.141   -2.835   -1.969   -1.756   -2.304   -3.529   -5.339
   argmax mixLL: dx=0 dy=0
  skLL (relative to (0,0))
   -110.092  -39.763  -11.168   -3.368   -4.404  -12.134  -29.247
    -32.542  -11.129   -3.044   -0.982   -1.617   -5.036  -12.840
     -7.782   -2.631   -0.669   -0.154   -0.624   -2.645   -7.143
     -3.293   -1.226   -0.266    0.000   -0.537   -2.609   -7.116
     -4.234   -1.692   -0.548   -0.307   -1.166   -4.234  -10.942
     -8.567   -3.660   -1.561   -1.275   -3.021   -8.693  -20.437
    -17.796   -8.014   -3.725   -3.282   -6.968  -17.638  -38.119
   argmax skLL: dx=0 dy=0
  top1
      0.024    0.035    0.047    0.053    0.055    0.041    0.027
      0.031    0.049    0.063    0.074    0.071    0.053    0.035
      0.041    0.063    0.080    0.100    0.088    0.064    0.038
      0.045    0.067    0.093    0.107    0.090    0.066    0.043
      0.041    0.063    0.083    0.095    0.078    0.055    0.038
      0.036    0.051    0.064    0.071    0.057    0.045    0.025
      0.024    0.036    0.044    0.045    0.037    0.029    0.020
   argmax top1: dx=0 dy=0
  trueLL-meanLL (relative to (0,0))
     -1.577   -1.056   -0.740   -0.561   -0.484   -0.542   -0.722
     -1.100   -0.700   -0.430   -0.248   -0.149   -0.191   -0.373
     -0.745   -0.449   -0.230   -0.059    0.048    0.023   -0.146
     -0.577   -0.339   -0.152    0.000    0.096    0.061   -0.125
     -0.610   -0.382   -0.206   -0.074   -0.011   -0.092   -0.338
     -0.801   -0.560   -0.384   -0.275   -0.264   -0.419   -0.755
     -1.096   -0.841   -0.665   -0.586   -0.636   -0.876   -1.308
   argmax trueLL-meanLL: dx=1 dy=0
  sk-top1
      0.031    0.040    0.050    0.054    0.055    0.048    0.036
      0.041    0.049    0.064    0.082    0.081    0.070    0.052
      0.054    0.070    0.089    0.103    0.101    0.083    0.063
      0.058    0.076    0.102    0.115    0.110    0.088    0.066
      0.053    0.075    0.096    0.105    0.099    0.079    0.054
      0.045    0.062    0.080    0.082    0.071    0.050    0.036
      0.032    0.041    0.056    0.061    0.049    0.036    0.028
   argmax sk-top1: dx=0 dy=0
   [senc mice1 s4] iter 0: session shifts (dx,dy) [[-3.25, 0.68], [-0.64, 1.65], [3.89, -2.33]] | -wSSE best/at0 per session [[-539.27, -543.432], [-534.606, -536.053], [-534.774, -542.082]]
   [senc mice1 s4] iter 1: session shifts (dx,dy) [[-3.34, 0.66], [-0.51, 1.44], [3.85, -2.09]] | -wSSE best/at0 per session [[-539.32, -543.474], [-534.674, -535.883], [-534.753, -542.085]]
   [senc mice1 s4] iter 2: session shifts (dx,dy) [[-3.38, 0.59], [-0.48, 1.33], [3.86, -1.92]] | -wSSE best/at0 per session [[-539.357, -543.501], [-534.629, -535.744], [-534.806, -542.097]]
   [senc mice1 s4] iter 3: session shifts (dx,dy) [[-3.4, 0.53], [-0.48, 1.27], [3.88, -1.79]] | -wSSE best/at0 per session [[-539.41, -543.523], [-534.619, -535.678], [-534.877, -542.111]]
[st mice1 s4 enc=cnn {}] top1/round [0.2715, 0.2929, 0.3151, 0.317, 0.3202, 0.3195, 0.3191, 0.3195, 0.3199, 0.3199, 0.3199] | hungarian 0.3319 sinkhorn-argmax 0.3421 meanmaxP 0.358 (958s)
[senc mice1 s4] shifts (dx,dy) per source session [[-3.4, 0.53], [-0.48, 1.27], [3.88, -1.79]] | per-session cross-fitted FEV shift-aware [np.float64(0.665), np.float64(0.684), np.float64(0.643)] vs pooled-fit [np.float64(0.613), np.float64(0.649), np.float64(0.523)]
  label-free mixLL (calibrated slope b, error h; relative to max): argmax (dx,dy) = (+3.27,-1.04); rows dy=-4..4, cols dx=-4..4
   -11.229  -6.732  -3.713  -2.127  -1.470  -1.144  -0.995  -0.998  -1.188
    -6.589  -3.847  -2.228  -1.459  -1.037  -0.731  -0.529  -0.462  -0.562
    -3.582  -2.280  -1.559  -1.100  -0.746  -0.453  -0.228  -0.116  -0.162
    -2.402  -1.779  -1.316  -0.934  -0.607  -0.325  -0.110   0.000  -0.034
    -2.126  -1.673  -1.278  -0.924  -0.613  -0.353  -0.177  -0.134  -0.255
    -2.151  -1.728  -1.351  -1.017  -0.733  -0.520  -0.461  -0.649  -1.091
    -2.371  -1.909  -1.509  -1.177  -0.934  -0.849  -1.095  -1.740  -2.632
    -2.793  -2.224  -1.762  -1.415  -1.239  -1.414  -2.137  -3.283  -4.599
    -3.430  -2.680  -2.113  -1.739  -1.661  -2.205  -3.470  -5.064  -7.124
  top1 (truth): argmax (dx,dy) = (+2.64,-0.29); rows dy=-4..4, cols dx=-4..4
     0.009   0.016   0.028   0.045   0.060   0.073   0.079   0.082   0.075
     0.023   0.032   0.054   0.071   0.091   0.112   0.121   0.122   0.116
     0.041   0.057   0.079   0.112   0.132   0.150   0.160   0.169   0.155
     0.057   0.081   0.111   0.139   0.167   0.185   0.197   0.198   0.181
     0.073   0.099   0.127   0.150   0.175   0.205   0.204   0.207   0.189
     0.073   0.095   0.118   0.150   0.166   0.183   0.184   0.171   0.142
     0.060   0.078   0.102   0.120   0.140   0.144   0.139   0.119   0.094
     0.045   0.053   0.068   0.090   0.103   0.103   0.086   0.063   0.046
     0.026   0.036   0.052   0.058   0.067   0.060   0.053   0.036   0.027
   [senc mice1 s5] iter 0: session shifts (dx,dy) [[-4.06, 0.96], [-1.09, 1.68], [3.35, -2.24], [1.81, -0.4]] | -wSSE best/at0 per session [[-540.337, -546.279], [-533.467, -535.381], [-532.281, -537.865], [-529.335, -530.481]]
   [senc mice1 s5] iter 1: session shifts (dx,dy) [[-4.09, 1.04], [-1.09, 1.55], [3.35, -2.13], [1.83, -0.46]] | -wSSE best/at0 per session [[-540.241, -546.318], [-533.515, -535.168], [-532.311, -538.016], [-529.321, -530.548]]
[t2s mice1 s4 target shift (3.27,-1.04) rho=1.0 {}] init top1 0.2391 | top1/round [0.2391, 0.2718, 0.2882, 0.2889, 0.2915, 0.294, 0.2951, 0.2955, 0.2959, 0.2959, 0.2962] | hungarian 0.3122 sinkhorn-argmax 0.3235 meanmaxP 0.341 (642s)
[senc mice1 s5] shifts (dx,dy) per source session [[-4.09, 1.04], [-1.09, 1.55], [3.35, -2.13], [1.83, -0.46]] | per-session cross-fitted FEV shift-aware [np.float64(0.643), np.float64(0.7), np.float64(0.684), np.float64(0.768)] vs pooled-fit [np.float64(0.557), np.float64(0.659), np.float64(0.591), np.float64(0.734)]
  label-free mixLL (calibrated slope b, error h; relative to max): argmax (dx,dy) = (+0.53,+0.83); rows dy=-4..4, cols dx=-4..4
   -14.076  -8.165  -4.738  -2.364  -1.564  -1.409  -1.487  -1.693  -2.027
    -8.610  -4.986  -2.512  -1.424  -1.074  -0.999  -1.077  -1.260  -1.549
    -4.268  -2.300  -1.282  -0.851  -0.672  -0.633  -0.717  -0.903  -1.182
    -2.014  -1.211  -0.752  -0.483  -0.337  -0.313  -0.409  -0.610  -0.898
    -1.342  -0.857  -0.496  -0.240  -0.098  -0.078  -0.191  -0.427  -0.767
    -1.208  -0.767  -0.409  -0.148  -0.006   0.000  -0.161  -0.499  -1.004
    -1.297  -0.846  -0.482  -0.224  -0.101  -0.155  -0.458  -1.053  -1.883
    -1.587  -1.101  -0.718  -0.468  -0.389  -0.573  -1.147  -2.127  -3.314
    -2.074  -1.524  -1.108  -0.858  -0.835  -1.207  -2.150  -3.526  -5.111
[mveb2 mice1 s4 enc=mt] enc-only 0.1638 | scalar EB 0.2147
   per-direction EB c=1.0 K=None: top1 0.2001 (full-cov LL 0.1841) | gains top-10 dirs [0.34, 0.23, 0.0, 0.26, 0.32, 0.18, 0.07, 0.27, 0.0, 0.21] #g>.3 18 #g>.05 304
   per-direction EB c=1.0 K=200: top1 0.1940 (full-cov LL 0.1889) | gains top-10 dirs [0.34, 0.23, 0.0, 0.26, 0.32, 0.18, 0.07, 0.27, 0.0, 0.21] #g>.3 18 #g>.05 198
   per-direction EB c=1.0 K=60: top1 0.1987 (full-cov LL 0.1954) | gains top-10 dirs [0.34, 0.23, 0.0, 0.26, 0.32, 0.18, 0.07, 0.27, 0.0, 0.21] #g>.3 5 #g>.05 58
   [senc mice1 s2] iter 0: session shifts (dx,dy) [[-4.11, 1.46], [2.68, -1.51], [1.43, 0.06]] | -wSSE best/at0 per session [[-541.445, -548.197], [-531.809, -535.274], [-530.145, -530.87]]
   per-direction EB c=1.0 K=20: top1 0.1896 (full-cov LL 0.1903) | gains top-10 dirs [0.34, 0.23, 0.0, 0.26, 0.32, 0.18, 0.07, 0.27, 0.0, 0.21] #g>.3 3 #g>.05 18
[oracle2 mice1 s4] baseline 0.2162
   oracle whitened-signal-basis delta K=20 lam=100000 uniform: held-out-char top1 0.2631
   [senc mice1 s2] iter 1: session shifts (dx,dy) [[-4.05, 1.39], [2.59, -1.38], [1.45, -0.01]] | -wSSE best/at0 per session [[-541.328, -548.198], [-531.867, -535.246], [-530.186, -530.895]]
   oracle whitened-signal-basis delta K=20 lam=20000 uniform: held-out-char top1 0.2707
   oracle whitened-signal-basis delta K=60 lam=100000 uniform: held-out-char top1 0.2787
   oracle whitened-signal-basis delta K=60 lam=20000 uniform: held-out-char top1 0.2897
   oracle whitened-signal-basis delta K=60 lam=5000 uniform: held-out-char top1 0.2744
   oracle whitened-signal-basis delta K=200 lam=20000 uniform: held-out-char top1 0.2824
   per-direction EB c=2.0 K=None: top1 0.2096 (full-cov LL 0.2129) | gains top-10 dirs [0.2, 0.13, 0.0, 0.15, 0.19, 0.1, 0.04, 0.16, 0.0, 0.11] #g>.3 0 #g>.05 262
[blend mice1 s4 target (3.27,-1.04)] w_cnn=0.0: enc-only top1 0.1823 | EB top1 0.2391 | mean k 0.069
[blend mice1 s4 target (3.27,-1.04)] w_cnn=0.3: enc-only top1 0.2322 | EB top1 0.2813 | mean k 0.060
[blend mice1 s4 target (3.27,-1.04)] w_cnn=0.5: enc-only top1 0.2496 | EB top1 0.2940 | mean k 0.057
[blend mice1 s4 target (3.27,-1.04)] w_cnn=0.7: enc-only top1 0.2507 | EB top1 0.2937 | mean k 0.056
[blend mice1 s4 target (3.27,-1.04)] w_cnn=1.0: enc-only top1 0.2267 | EB top1 0.2715 | mean k 0.060
   per-direction EB c=2.0 K=200: top1 0.2009 (full-cov LL 0.2063) | gains top-10 dirs [0.2, 0.13, 0.0, 0.15, 0.19, 0.1, 0.04, 0.16, 0.0, 0.11] #g>.3 0 #g>.05 197
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2_cf w=1.0 w_cnn1=0.0: enc-only top1 0.2158 | EB top1 0.2602
   per-direction EB c=2.0 K=60: top1 0.1954 (full-cov LL 0.1892) | gains top-10 dirs [0.2, 0.13, 0.0, 0.15, 0.19, 0.1, 0.04, 0.16, 0.0, 0.11] #g>.3 0 #g>.05 57
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2_cf w=0.7 w_cnn1=0.0: enc-only top1 0.2271 | EB top1 0.2758
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2_cf w=0.5 w_cnn1=0.0: enc-only top1 0.2274 | EB top1 0.2707
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2_cf w=0.5 w_cnn1=0.25: enc-only top1 0.2336 | EB top1 0.2769
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2_cf w=0.35 w_cnn1=0.3: enc-only top1 0.2311 | EB top1 0.2791
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2cal_cf w=1.0 w_cnn1=0.0: enc-only top1 0.2052 | EB top1 0.2627
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2cal_cf w=0.7 w_cnn1=0.0: enc-only top1 0.2296 | EB top1 0.2758
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2cal_cf w=0.5 w_cnn1=0.0: enc-only top1 0.2296 | EB top1 0.2758
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2cal_cf w=0.5 w_cnn1=0.25: enc-only top1 0.2336 | EB top1 0.2828
[blend2 mice1 s4 target (3.27,-1.04)] b5_cnn2cal_cf w=0.35 w_cnn1=0.3: enc-only top1 0.2344 | EB top1 0.2824
[blend2 mice1 s4 target (3.27,-1.04)] b5_stack2_cf w=1.0 w_cnn1=0.0: enc-only top1 0.2060 | EB top1 0.2573
[blend2 mice1 s4 target (3.27,-1.04)] b5_stack2_cf w=0.7 w_cnn1=0.0: enc-only top1 0.2245 | EB top1 0.2675
[blend2 mice1 s4 target (3.27,-1.04)] b5_stack2_cf w=0.5 w_cnn1=0.0: enc-only top1 0.2172 | EB top1 0.2682
[blend2 mice1 s4 target (3.27,-1.04)] b5_stack2_cf w=0.5 w_cnn1=0.25: enc-only top1 0.2260 | EB top1 0.2740
[blend2 mice1 s4 target (3.27,-1.04)] b5_stack2_cf w=0.35 w_cnn1=0.3: enc-only top1 0.2311 | EB top1 0.2755
   per-direction EB c=2.0 K=20: top1 0.1805 (full-cov LL 0.1838) | gains top-10 dirs [0.2, 0.13, 0.0, 0.15, 0.19, 0.1, 0.04, 0.16, 0.0, 0.11] #g>.3 0 #g>.05 17
[mveb2 mice1 s4 enc=cnn] enc-only 0.2267 | scalar EB 0.2718
   per-direction EB c=1.0 K=None: top1 0.2726 (full-cov LL 0.2787) | gains top-10 dirs [0.08, 0.1, 0.02, 0.0, 0.09, 0.02, 0.09, 0.02, 0.02, 0.07] #g>.3 0 #g>.05 159
[senc mice1 s2] shifts (dx,dy) per source session [[-4.05, 1.39], [2.59, -1.38], [1.45, -0.01]] | per-session cross-fitted FEV shift-aware [np.float64(0.638), np.float64(0.697), np.float64(0.755)] vs pooled-fit [np.float64(0.525), np.float64(0.641), np.float64(0.727)]
  label-free mixLL (calibrated slope b, error h; relative to max): argmax (dx,dy) = (-1.02,+1.39); rows dy=-4..4, cols dx=-4..4
   -21.725 -11.283  -6.447  -3.138  -1.883  -1.782  -1.967  -2.327  -2.919
   -11.717  -6.614  -3.406  -1.690  -1.276  -1.292  -1.464  -1.744  -2.155
    -5.300  -2.833  -1.371  -0.881  -0.800  -0.881  -1.063  -1.326  -1.674
    -1.932  -0.975  -0.560  -0.429  -0.441  -0.554  -0.751  -1.022  -1.359
    -0.787  -0.403  -0.201  -0.140  -0.183  -0.313  -0.530  -0.828  -1.197
    -0.473  -0.196  -0.045   0.000  -0.050  -0.193  -0.448  -0.847  -1.378
    -0.482  -0.211  -0.061  -0.018  -0.075  -0.257  -0.638  -1.290  -2.157
    -0.733  -0.432  -0.261  -0.207  -0.277  -0.549  -1.171  -2.216  -3.501
    -1.226  -0.863  -0.650  -0.574  -0.661  -1.078  -2.056  -3.553  -5.303
  top1 (truth): argmax (dx,dy) = (-1.02,+2.00); rows dy=-4..4, cols dx=-4..4
     0.004   0.007   0.015   0.026   0.027   0.026   0.021   0.018   0.015
     0.009   0.018   0.037   0.044   0.048   0.047   0.039   0.032   0.022
     0.024   0.048   0.068   0.076   0.076   0.069   0.060   0.050   0.038
     0.067   0.093   0.106   0.113   0.116   0.104   0.087   0.072   0.052
     0.114   0.133   0.158   0.160   0.151   0.141   0.118   0.092   0.069
     0.156   0.175   0.191   0.198   0.192   0.177   0.143   0.114   0.082
     0.173   0.187   0.208   0.215   0.207   0.189   0.147   0.110   0.074
     0.155   0.173   0.189   0.198   0.185   0.158   0.124   0.084   0.056
     0.124   0.143   0.147   0.154   0.145   0.114   0.092   0.053   0.035
[final mice1 s5] label-free target position (dx,dy) = (+0.53,+0.83); source positions [[-4.09, 1.04], [-1.09, 1.55], [3.35, -2.13], [1.83, -0.46]]
[t2s mice1 s4 target shift (3.27,-1.04) rho=1.0 wcnn=0.5 {}] init top1 0.2940 | top1/round [0.294, 0.3424, 0.3512, 0.3526, 0.353, 0.3519, 0.3523, 0.353, 0.353, 0.3523, 0.3526] | hungarian 0.3592 sinkhorn-argmax 0.3792 meanmaxP 0.350 (667s)
   [senc mice2 s5] iter 0: session shifts (dx,dy) [[0.32, -2.25], [-0.4, 2.16], [0.19, -0.64], [-0.11, 0.73]] | -wSSE best/at0 per session [[-309.17, -310.29], [-303.876, -305.007], [-306.504, -306.518], [-293.878, -294.032]]
[blend3 mice1 s4] cnn2 src-readouts @target: enc-only top1 0.2726 | EB top1 0.3206
[blend3 mice1 s4] cnn2 shared-readout @target (leaky): enc-only top1 0.2693 | EB top1 0.3228
[blend3 mice1 s4] cnn2 0.5 + cnn1 0 + shift-mt 0.5: enc-only top1 0.2795 | EB top1 0.3253
[blend3 mice1 s4] cnn2 0.5 + cnn1 0.25 + shift-mt 0.25: enc-only top1 0.2926 | EB top1 0.3322
[blend3 mice1 s4] cnn2 0.34 + cnn1 0.33 + shift-mt 0.33: enc-only top1 0.2849 | EB top1 0.3246
[blend3 mice1 s4] cnn2 0.6 + cnn1 0.2 + shift-mt 0.2: enc-only top1 0.2889 | EB top1 0.3279
[blend3 mice1 s4] cnn2 0.7 + cnn1 0.3 + shift-mt 0: enc-only top1 0.2766 | EB top1 0.3191
   [senc mice2 s5] iter 1: session shifts (dx,dy) [[0.32, -2.1], [-0.37, 1.94], [0.19, -0.61], [-0.13, 0.77]] | -wSSE best/at0 per session [[-309.186, -310.236], [-303.922, -304.976], [-306.499, -306.504], [-293.862, -294.049]]
   [senc mice2 s5] iter 2: session shifts (dx,dy) [[0.34, -1.99], [-0.36, 1.83], [0.16, -0.58], [-0.13, 0.75]] | -wSSE best/at0 per session [[-309.218, -310.21], [-303.966, -304.958], [-306.495, -306.495], [-293.865, -294.049]]
[evalp t2s_mice1_3_lfb.npz] T=1.0: NLL 3.282 sinkhorn-argmax acc 0.3774 mean maxP 0.556 (calibration gap +0.179)
[evalp t2s_mice1_3_lfb.npz] T=1.5: NLL 2.813 sinkhorn-argmax acc 0.3843 mean maxP 0.440 (calibration gap +0.056)
[final real mice1 s5] saved t2_mice1.npz | mean maxP 0.384 | unique glyphs in assign 2200 | agreement between argmax and mbr_hung 0.757 (853s)
   yardstick agreement with public-release crisp rows: init argmax 0.3901 | final argmax 0.4356 sinkhorn-argmax 0.4691 mbr_hung 0.4498 hungarian 0.4465 (n=2748)
[evalp t2s_mice1_3_lfb.npz] T=2.0: NLL 2.763 sinkhorn-argmax acc 0.3792 mean maxP 0.351 (calibration gap -0.029)
[evalp t2s_mice1_3_lfb.npz] T=3.0: NLL 3.036 sinkhorn-argmax acc 0.3770 mean maxP 0.229 (calibration gap -0.148)
[evalp t2s_mice1_3_lfb.npz] T=4.0: NLL 3.424 sinkhorn-argmax acc 0.3712 mean maxP 0.155 (calibration gap -0.216)
[evalp t2s_mice1_3_lfb.npz] T=6.0: NLL 4.141 sinkhorn-argmax acc 0.3530 mean maxP 0.079 (calibration gap -0.274)
[senc mice2 s5] shifts (dx,dy) per source session [[0.34, -1.99], [-0.36, 1.83], [0.16, -0.58], [-0.13, 0.75]] | per-session cross-fitted FEV shift-aware [np.float64(0.794), np.float64(0.73), np.float64(0.823), np.float64(0.705)] vs pooled-fit [np.float64(0.769), np.float64(0.695), np.float64(0.819), np.float64(0.703)]
  label-free mixLL (calibrated slope b, error h; relative to max): argmax (dx,dy) = (-0.30,+1.95); rows dy=-4..4, cols dx=-4..4
    -6.264  -3.521  -1.734  -0.930  -0.711  -0.743  -1.000  -1.530  -2.371
    -3.710  -1.870  -0.929  -0.597  -0.507  -0.554  -0.755  -1.122  -1.678
    -1.700  -0.905  -0.546  -0.394  -0.344  -0.404  -0.591  -0.896  -1.304
    -0.903  -0.563  -0.364  -0.250  -0.212  -0.282  -0.473  -0.766  -1.139
    -0.676  -0.425  -0.251  -0.137  -0.104  -0.184  -0.389  -0.704  -1.107
    -0.656  -0.372  -0.181  -0.060  -0.028  -0.121  -0.360  -0.747  -1.267
    -0.837  -0.425  -0.173  -0.030   0.000  -0.125  -0.455  -1.021  -1.795
    -1.311  -0.658  -0.262  -0.062  -0.034  -0.233  -0.747  -1.595  -2.678
    -2.038  -1.081  -0.464  -0.160  -0.135  -0.457  -1.229  -2.389  -3.795
[evalp t2s_mice1_3_lfb.npz] NLL-best T=2.0 | hung: acc 0.3592 OCF300 52.23 | argmax: acc 0.3792 OCF300 53.20 | mbr: acc 0.3839 OCF300 54.83 | mbr_hung: acc 0.3661 OCF300 53.77 | rawargmax: acc 0.3526 OCF300 51.51
[t2s mice1 s4 target shift (3.27,-1.04) rho=1.0 wcnn=0.25 wcnn2=0.5 {}] init top1 0.3322 | top1/round [0.3322, 0.3661, 0.3723, 0.3766, 0.3785, 0.3795, 0.3785, 0.3781, 0.3785, 0.3788, 0.3785] | hungarian 0.3734 sinkhorn-argmax 0.3923 meanmaxP 0.356 (658s)
[final mice1 s5] label-free target position (dx,dy) = (+0.53,+0.83); source positions [[-4.09, 1.04], [-1.09, 1.55], [3.35, -2.13], [1.83, -0.46]]
[final mice2 s5] label-free target position (dx,dy) = (-0.30,+1.95); source positions [[0.34, -1.99], [-0.36, 1.83], [0.16, -0.58], [-0.13, 0.75]]
[evalp t2s_mice1_3_lf3.npz] T=1.0: NLL 3.101 sinkhorn-argmax acc 0.3923 mean maxP 0.565 (calibration gap +0.173)
[gain mice1 s4 t2s_mice1_3_lf3.npz] baseline top1 0.3788
   (a) scale prior sd 0.05: profile top1 0.3774 | marginal top1 0.3781
   (a) scale prior sd 0.1: profile top1 0.3770 | marginal top1 0.3774
   (a) scale prior sd 0.2: profile top1 0.3770 | marginal top1 0.3785
   (a) scale prior sd 0.4: profile top1 0.3715 | marginal top1 0.3745
   target rows: ML gain vs own true template: mean 0.899 sd 0.256 (sd expected from noise alone 0.171)
[evalp t2s_mice1_3_lf3.npz] T=1.5: NLL 2.685 sinkhorn-argmax acc 0.3963 mean maxP 0.448 (calibration gap +0.051)
   [senc mice2 s4] iter 0: session shifts (dx,dy) [[0.3, -2.0], [-0.43, 2.39], [0.13, -0.4]] | -wSSE best/at0 per session [[-308.24, -309.28], [-304.514, -305.852], [-305.825, -305.825]]
[evalp t2s_mice1_3_lf3.npz] T=2.0: NLL 2.660 sinkhorn-argmax acc 0.3923 mean maxP 0.357 (calibration gap -0.036)
   [senc mice2 s4] iter 1: session shifts (dx,dy) [[0.28, -1.79], [-0.39, 2.13], [0.1, -0.35]] | -wSSE best/at0 per session [[-308.305, -309.209], [-304.541, -305.78], [-305.799, -305.799]]
[evalp t2s_mice1_3_lf3.npz] T=3.0: NLL 2.957 sinkhorn-argmax acc 0.3916 mean maxP 0.234 (calibration gap -0.158)
[evalp t2s_mice1_3_lf3.npz] T=4.0: NLL 3.357 sinkhorn-argmax acc 0.3799 mean maxP 0.160 (calibration gap -0.220)
   [senc mice2 s4] iter 2: session shifts (dx,dy) [[0.29, -1.67], [-0.38, 1.98], [0.09, -0.31]] | -wSSE best/at0 per session [[-308.381, -309.179], [-304.589, -305.742], [-305.789, -305.789]]
[evalp t2s_mice1_3_lf3.npz] T=6.0: NLL 4.085 sinkhorn-argmax acc 0.3643 mean maxP 0.082 (calibration gap -0.282)
   [senc mice2 s4] iter 3: session shifts (dx,dy) [[0.3, -1.59], [-0.38, 1.88], [0.08, -0.29]] | -wSSE best/at0 per session [[-308.44, -309.164], [-304.633, -305.72], [-305.785, -305.785]]
[final real mice2 s5 wcnn2=0.5 wcnn=0.25] saved t2_mice2.npz | mean maxP 0.093 | unique glyphs in assign 1804 | agreement between argmax and mbr_hung 0.507 (330s)
   yardstick agreement with public-release crisp rows: init argmax 0.3650 | final argmax 0.3720 sinkhorn-argmax 0.3769 mbr_hung 0.3361 hungarian 0.3460 (n=1422)
[senc mice2 s4] shifts (dx,dy) per source session [[0.3, -1.59], [-0.38, 1.88], [0.08, -0.29]] | per-session cross-fitted FEV shift-aware [np.float64(0.789), np.float64(0.689), np.float64(0.814)] vs pooled-fit [np.float64(0.769), np.float64(0.648), np.float64(0.809)]
  label-free mixLL (calibrated slope b, error h; relative to max): argmax (dx,dy) = (-0.07,+1.44); rows dy=-4..4, cols dx=-4..4
    -8.198  -4.439  -2.173  -0.904  -0.528  -0.558  -0.901  -1.626  -2.783
    -4.778  -2.389  -1.007  -0.476  -0.314  -0.349  -0.563  -0.997  -1.719
    -2.099  -0.974  -0.461  -0.251  -0.178  -0.214  -0.374  -0.665  -1.103
    -0.910  -0.492  -0.261  -0.138  -0.091  -0.128  -0.272  -0.522  -0.878
    -0.627  -0.354  -0.181  -0.076  -0.034  -0.075  -0.225  -0.490  -0.864
    -0.618  -0.330  -0.147  -0.040   0.000  -0.052  -0.232  -0.575  -1.086
    -0.824  -0.399  -0.152  -0.032  -0.002  -0.089  -0.370  -0.922  -1.723
    -1.319  -0.630  -0.227  -0.055  -0.049  -0.228  -0.727  -1.612  -2.772
    -2.074  -1.052  -0.411  -0.127  -0.145  -0.485  -1.293  -2.546  -4.093
  top1 (truth): argmax (dx,dy) = (+0.01,+0.28); rows dy=-4..4, cols dx=-4..4
     0.006   0.012   0.017   0.029   0.032   0.033   0.026   0.017   0.010
     0.012   0.020   0.031   0.035   0.044   0.043   0.036   0.027   0.017
     0.024   0.033   0.041   0.053   0.063   0.059   0.045   0.039   0.022
     0.035   0.041   0.054   0.064   0.074   0.068   0.057   0.045   0.039
     0.036   0.044   0.060   0.076   0.083   0.076   0.060   0.047   0.036
     0.032   0.043   0.059   0.072   0.081   0.075   0.059   0.043   0.032
     0.032   0.041   0.051   0.064   0.067   0.064   0.052   0.038   0.023
     0.024   0.033   0.042   0.052   0.058   0.050   0.040   0.030   0.016
     0.017   0.027   0.036   0.040   0.044   0.036   0.034   0.019   0.012
[final mice2 s4] label-free target position (dx,dy) = (-0.07,+1.44); source positions [[0.3, -1.59], [-0.38, 1.88], [0.08, -0.29]]
[evalp t2s_mice1_3_lf3.npz] NLL-best T=2.0 | hung: acc 0.3734 OCF300 53.19 | argmax: acc 0.3919 OCF300 54.12 | mbr: acc 0.3912 OCF300 55.49 | mbr_hung: acc 0.3781 OCF300 53.93 | rawargmax: acc 0.3785 OCF300 53.71
[final proxy mice2 s4 wcnn2=0.5 wcnn=0.25] init top1 0.1336 | top1/round [0.1336, 0.1532, 0.155, 0.1503, 0.1467, 0.1496] | hungarian 0.1394 sinkhorn-argmax(T=2.0) 0.1521 mean maxP 0.082 (368s)
[evalp proxy_mice2_s4.npz] T=1.0: NLL 4.619 sinkhorn-argmax acc 0.1550 mean maxP 0.239 (calibration gap +0.084)
[evalp proxy_mice2_s4.npz] T=1.5: NLL 4.457 sinkhorn-argmax acc 0.1554 mean maxP 0.132 (calibration gap -0.023)
[evalp proxy_mice2_s4.npz] T=2.0: NLL 4.610 sinkhorn-argmax acc 0.1521 mean maxP 0.082 (calibration gap -0.071)
   [senc mice2 s3] iter 0: session shifts (dx,dy) [[0.37, -2.45], [-0.33, 1.97], [-0.04, 0.47]] | -wSSE best/at0 per session [[-310.525, -311.822], [-304.559, -305.674], [-293.495, -293.546]]
[evalp proxy_mice2_s4.npz] T=3.0: NLL 5.036 sinkhorn-argmax acc 0.1463 mean maxP 0.039 (calibration gap -0.107)
[final real mice1 s5 wcnn2=0.5 wcnn=0.25] saved t2_mice1.npz | mean maxP 0.391 | unique glyphs in assign 2208 | agreement between argmax and mbr_hung 0.759 (1237s)
   yardstick agreement with public-release crisp rows: init argmax 0.4432 | final argmax 0.4687 sinkhorn-argmax 0.5000 mbr_hung 0.4803 hungarian 0.4738 (n=2748)
[final mice1 s2] label-free target position (dx,dy) = (-1.02,+1.39); source positions [[-4.05, 1.39], [2.59, -1.38], [1.45, -0.01]]
[evalp proxy_mice2_s4.npz] T=4.0: NLL 5.405 sinkhorn-argmax acc 0.1339 mean maxP 0.023 (calibration gap -0.111)
   [senc mice2 s3] iter 1: session shifts (dx,dy) [[0.35, -2.25], [-0.29, 1.74], [-0.06, 0.51]] | -wSSE best/at0 per session [[-310.513, -311.718], [-304.621, -305.629], [-293.503, -293.573]]
[evalp proxy_mice2_s4.npz] T=6.0: NLL 5.931 sinkhorn-argmax acc 0.1197 mean maxP 0.011 (calibration gap -0.109)
   [senc mice2 s3] iter 2: session shifts (dx,dy) [[0.35, -2.11], [-0.29, 1.63], [-0.07, 0.48]] | -wSSE best/at0 per session [[-310.541, -311.667], [-304.687, -305.613], [-293.518, -293.578]]
[evalp proxy_mice2_s4.npz] NLL-best T=1.5 | hung: acc 0.1394 OCF300 29.31 | argmax: acc 0.1554 OCF300 31.46 | mbr: acc 0.1397 OCF300 31.75 | mbr_hung: acc 0.1408 OCF300 30.25 | rawargmax: acc 0.1496 OCF300 30.42
[senc mice2 s3] shifts (dx,dy) per source session [[0.35, -2.11], [-0.29, 1.63], [-0.07, 0.48]] | per-session cross-fitted FEV shift-aware [np.float64(0.776), np.float64(0.727), np.float64(0.712)] vs pooled-fit [np.float64(0.744), np.float64(0.696), np.float64(0.71)]
  label-free mixLL (calibrated slope b, error h; relative to max): argmax (dx,dy) = (+0.12,-0.83); rows dy=-4..4, cols dx=-4..4
    -6.693  -3.495  -1.475  -0.544  -0.257  -0.300  -0.584  -1.151  -2.104
    -3.807  -1.781  -0.686  -0.247  -0.102  -0.146  -0.355  -0.749  -1.386
    -1.778  -0.830  -0.353  -0.115  -0.025  -0.065  -0.247  -0.570  -1.046
    -0.984  -0.534  -0.246  -0.072   0.000  -0.044  -0.225  -0.537  -0.958
    -0.806  -0.468  -0.230  -0.076  -0.013  -0.064  -0.257  -0.588  -1.032
    -0.875  -0.511  -0.269  -0.119  -0.060  -0.125  -0.352  -0.762  -1.345
    -1.219  -0.702  -0.380  -0.207  -0.151  -0.249  -0.585  -1.222  -2.117
    -1.944  -1.127  -0.615  -0.356  -0.297  -0.479  -1.056  -2.060  -3.329
    -2.960  -1.789  -0.995  -0.580  -0.507  -0.840  -1.776  -3.180  -4.824
  top1 (truth): argmax (dx,dy) = (+0.70,-0.03); rows dy=-4..4, cols dx=-4..4
     0.010   0.023   0.041   0.051   0.064   0.061   0.046   0.036   0.026
     0.021   0.037   0.053   0.068   0.081   0.080   0.067   0.050   0.035
     0.036   0.047   0.070   0.083   0.091   0.095   0.087   0.067   0.048
     0.046   0.061   0.080   0.097   0.100   0.103   0.091   0.077   0.055
     0.045   0.064   0.083   0.095   0.104   0.108   0.094   0.075   0.056
     0.037   0.054   0.076   0.090   0.100   0.102   0.083   0.061   0.049
     0.026   0.041   0.063   0.076   0.088   0.080   0.059   0.047   0.033
     0.021   0.032   0.043   0.053   0.067   0.059   0.043   0.031   0.020
     0.016   0.020   0.028   0.040   0.044   0.040   0.031   0.019   0.014
[final mice2 s3] label-free target position (dx,dy) = (+0.12,-0.83); source positions [[0.35, -2.11], [-0.29, 1.63], [-0.07, 0.48]]
[final proxy mice1 s2 wcnn2=0.5 wcnn=0.25] init top1 0.3497 | top1/round [0.3497, 0.3905, 0.4021, 0.4054, 0.4043, 0.4036, 0.4025, 0.4025, 0.4014, 0.4014, 0.4021] | hungarian 0.4108 sinkhorn-argmax(T=2.0) 0.4312 mean maxP 0.394 (701s)
[evalp proxy_mice1_s2.npz] T=1.0: NLL 2.797 sinkhorn-argmax acc 0.4312 mean maxP 0.595 (calibration gap +0.164)
[evalp proxy_mice1_s2.npz] T=1.5: NLL 2.414 sinkhorn-argmax acc 0.4345 mean maxP 0.485 (calibration gap +0.050)
[evalp proxy_mice1_s2.npz] T=2.0: NLL 2.390 sinkhorn-argmax acc 0.4312 mean maxP 0.394 (calibration gap -0.038)
[evalp proxy_mice1_s2.npz] T=3.0: NLL 2.679 sinkhorn-argmax acc 0.4283 mean maxP 0.262 (calibration gap -0.166)
[evalp proxy_mice1_s2.npz] T=4.0: NLL 3.083 sinkhorn-argmax acc 0.4199 mean maxP 0.178 (calibration gap -0.242)
[evalp proxy_mice1_s2.npz] T=6.0: NLL 3.840 sinkhorn-argmax acc 0.3988 mean maxP 0.089 (calibration gap -0.310)
[final proxy mice2 s3 wcnn2=0.5 wcnn=0.25] init top1 0.1903 | top1/round [0.1903, 0.2118, 0.2122, 0.2118, 0.2122, 0.2111] | hungarian 0.2012 sinkhorn-argmax(T=1.5) 0.2253 mean maxP 0.169 (175s)
[evalp proxy_mice2_s3.npz] T=1.0: NLL 3.775 sinkhorn-argmax acc 0.2223 mean maxP 0.286 (calibration gap +0.064)
[evalp proxy_mice2_s3.npz] T=1.5: NLL 3.753 sinkhorn-argmax acc 0.2253 mean maxP 0.169 (calibration gap -0.056)
[evalp proxy_mice2_s3.npz] T=2.0: NLL 3.975 sinkhorn-argmax acc 0.2216 mean maxP 0.108 (calibration gap -0.113)
[evalp proxy_mice2_s3.npz] T=3.0: NLL 4.485 sinkhorn-argmax acc 0.2100 mean maxP 0.054 (calibration gap -0.156)
[evalp proxy_mice2_s3.npz] T=4.0: NLL 4.910 sinkhorn-argmax acc 0.2078 mean maxP 0.032 (calibration gap -0.176)
[evalp proxy_mice2_s3.npz] T=6.0: NLL 5.513 sinkhorn-argmax acc 0.1896 mean maxP 0.015 (calibration gap -0.174)
[evalp proxy_mice1_s2.npz] NLL-best T=2.0 | hung: acc 0.4108 OCF300 54.30 | argmax: acc 0.4312 OCF300 53.82 | mbr: acc 0.4287 OCF300 55.49 | mbr_hung: acc 0.4174 OCF300 56.40 | rawargmax: acc 0.4021 OCF300 53.23
[evalp proxy_mice1_s4.npz] T=1.0: NLL 4.029 sinkhorn-argmax acc 0.3104 mean maxP 0.552 (calibration gap +0.242)
[evalp proxy_mice1_s4.npz] T=1.5: NLL 3.314 sinkhorn-argmax acc 0.3162 mean maxP 0.436 (calibration gap +0.120)
[evalp proxy_mice1_s4.npz] T=2.0: NLL 3.142 sinkhorn-argmax acc 0.3210 mean maxP 0.346 (calibration gap +0.025)
[evalp proxy_mice1_s4.npz] T=3.0: NLL 3.298 sinkhorn-argmax acc 0.3155 mean maxP 0.224 (calibration gap -0.092)
[evalp proxy_mice1_s4.npz] T=4.0: NLL 3.632 sinkhorn-argmax acc 0.3130 mean maxP 0.150 (calibration gap -0.163)
[evalp proxy_mice1_s4.npz] T=6.0: NLL 4.297 sinkhorn-argmax acc 0.3013 mean maxP 0.075 (calibration gap -0.227)
[evalp proxy_mice2_s3.npz] NLL-best T=1.5 | hung: acc 0.2012 OCF300 36.30 | argmax: acc 0.2256 OCF300 37.67 | mbr: acc 0.2122 OCF300 37.44 | mbr_hung: acc 0.2089 OCF300 37.33 | rawargmax: acc 0.2111 OCF300 35.49
[evalp proxy_mice1_s4.npz] NLL-best T=2.0 | hung: acc 0.2969 OCF300 44.60 | argmax: acc 0.3210 OCF300 47.11 | mbr: acc 0.3228 OCF300 48.82 | mbr_hung: acc 0.3042 OCF300 46.73 | rawargmax: acc 0.3031 OCF300 46.35
[evalp proxy_mice2_s4.npz] T=1.0: NLL 5.075 sinkhorn-argmax acc 0.1343 mean maxP 0.262 (calibration gap +0.128)
[evalp proxy_mice2_s4.npz] T=1.5: NLL 4.708 sinkhorn-argmax acc 0.1317 mean maxP 0.146 (calibration gap +0.014)
[evalp proxy_mice2_s4.npz] T=2.0: NLL 4.772 sinkhorn-argmax acc 0.1259 mean maxP 0.088 (calibration gap -0.037)
[final real mice1 s5 wcnn2=0.5 wcnn=0.25] saved t2_mice1.npz | mean maxP 0.391 | unique glyphs in assign 2184 | agreement between argmax and mbr_hung 0.759 (72s)
[evalp proxy_mice2_s4.npz] T=3.0: NLL 5.127 sinkhorn-argmax acc 0.1208 mean maxP 0.041 (calibration gap -0.080)
[evalp proxy_mice2_s4.npz] T=4.0: NLL 5.468 sinkhorn-argmax acc 0.1161 mean maxP 0.024 (calibration gap -0.092)
[evalp proxy_mice2_s4.npz] T=6.0: NLL 5.972 sinkhorn-argmax acc 0.1066 mean maxP 0.011 (calibration gap -0.096)
[final real mice2 s5 wcnn2=0.5 wcnn=0.25] saved t2_mice2.npz | mean maxP 0.149 | unique glyphs in assign 1905 | agreement between argmax and mbr_hung 0.585 (70s)
[evalp proxy_mice2_s4.npz] NLL-best T=1.5 | hung: acc 0.1252 OCF300 27.75 | argmax: acc 0.1317 OCF300 29.43 | mbr: acc 0.1277 OCF300 30.43 | mbr_hung: acc 0.1248 OCF300 29.48 | rawargmax: acc 0.1281 OCF300 29.97

# SUMMARY (STREAM T2B) -- final recipe = final.py (uses t2s.py, tshift.py, senc.py, t2b.py, enc.py, lib.py + exp_t2/selftrain.py, exp_t3/decide.py)

## Headline
Held-out-session proxies (2748-way, fit on the other 3 sessions), top-1 of final-round argmax / Hungarian / Sinkhorn-argmax, and OFFICIAL OCF
on the same 300 random rows (evalp.py, seed 1):
| proxy | round 1 (exp_t2) top-1 | T2B top-1 | round-1 OCF300 (sk-argmax / mbr) | T2B OCF300 (hung / sk-argmax / mbr / mbr_hung) |
|---|---|---|---|---|
| mice1 s4 | .303 / .297 / .321 | .379 / .373 / .392 | 47.1 / 48.8 | 53.2 / 54.1 / 55.5 / 53.9 |
| mice1 s2 (never used for tuning) | .314 / .306 / .330 (verifier) | .402 / .411 / .431 | n/a | 54.3 / 53.8 / 55.5 / 56.4 |
| mice2 s4 | .128 / .125 / .134 | .150 / .139 / .155 | 29.4 / 30.4 | 29.3 / 31.5 / 31.8 / 30.3 |
| mice2 s3 (never used for tuning) | .177 / .166 / .186 (verifier) | .211 / .201 / .225 | n/a | 36.3 / 37.7 / 37.4 / 37.3 |
Real session 5, agreement with the public release's crisp rows (YARDSTICK ONLY, 3 looks in total: mice1 2-way, mice1 3-way, mice2 3-way):
mice1 (2748 rows): round 1 .427 -> 2-way blend .469 -> final 3-way .500 (Sinkhorn-argmax); init before self-training .443.
mice2 (1422 crisp rows): round 1 .294 -> final .377 (Sinkhorn-argmax, T=2 at the time of the look).
What each proxy excludes: the held-out session's labels are never used (encoder, positions of the SOURCE sessions, noise covariance, EB shrinkage, session-deviation
encoders: source sessions only; target: unlabeled trials only -> own z-score, label-free position, leave-one-trial-out self-training).
CAVEAT (not fully clean): the two CNN priors (exp_enc round-1 CNN, exp_enc2 STN-CNN) are cross-fitted over CHARS, but their shared core (and STN / shared
readout) were trained with the held-out session's responses to OTHER chars; only readouts of the source sessions are used. Also, in the proxies the held-out
session is placed on ENC2's prediction grid at its LABELLED position (SHIFTS.md v4; ENC2's own label-free fit is within ~1 px). Fully clean reference points
(own encoders only): mice1 s4 shift-aware ridge alone .296 / .312 / .324, round-1 .303 / .297 / .321. The real session-5 run has neither caveat.

## What was found (the answer to "what is missing")
1. T2 is TEMPLATE-limited, and the template is essentially the ENCODER. mice1 s4: pooled 12-trial means alone 4.4% top-1; encoder alone 16.4%;
   scalar EB 21.6%. Simulation with the templates taken as truth + real noise (trial half-differences): 52-55%. So everything is decided by how well the
   encoder predicts the session-specific response in the noise-whitened fine directions; FEV is a poor proxy (KRR: FEV .64 but 9% top-1; CNN: .74 and 23%).
2. GLYPH POSITION IS SESSION-SPECIFIC (confirmed independently of ENC2 with the Gabor ridge). Positions (dx right, dy down, px, mean = 0):
   mice1 s1..s4 = (-4.1,+1.0) (-1.1,+1.6) (+3.4,-2.1) (+1.8,-0.5); mice2 = (+0.3,-2.0) (-0.4,+1.8) (+0.2,-0.6) (-0.1,+0.8).
   Session 5, label-free: mice1 (+0.53,+0.83), mice2 (-0.30,+1.95)  [ENC2: (0,+1.75) / (-0.75,+1.75); public write-up: (2,-1) / (2,0)].
   So session 5 is ~1-2 px BELOW the mean train position; the bigger effect is that training sessions are up to 7 px apart, i.e. pooled trial means and a
   position-agnostic encoder are a blur. Making the encoder position-aware: per-session cross-fitted FEV .56/.66/.59/.73 -> .64/.70/.68/.77 (mice1),
   encoder-only top-1 on held-out s4 .164 -> .207 at the right position.
   Label-free position pick vs labelled top-1 optimum on proxies: mice1 s4 (3.27,-1.04) vs (2.64,-0.29); mice1 s2 (-1.02,+1.39) vs (-1.02,+2.00);
   mice2 s4 (-0.07,+1.44) vs (0.01,+0.28) [flat surface: top-1 .075 vs .083]. The FIRST scan (shift1.py: position-blurred encoder, uncalibrated mixture LL)
   returned (0,0) everywhere -- a blurred encoder cannot see the shift; do not use shift1 surfaces as evidence of "no shift".
3. ENCODER BLEND is the main lever: mice1 s4 scalar-EB top-1 before self-training: Gabor ridge .216, shift-aware ridge .239, round-1 CNN .272,
   ENC2 STN-CNN at the target position .321, CNN1+shift-ridge .294, 0.5 ENC2 + 0.25 CNN1 + 0.25 shift-ridge .332 -> after self-training .379 (sk-argmax .392).
4. Self-training saturates its function class: a TRUE-LABEL oracle for (gain + session-deviation encoders + ridge delta), cross-fitted over chars, gives .308
   on mice1 s4, the label-free self-training .303. Better initial templates still help after self-training (.303 -> .320 -> .353 -> .379).
5. NULL RESULTS (mice1 s4 unless stated):
   - per-direction / calibrated likelihood: model error proportional to signal covariance (kappa 0.03-0.4): .214-.198 vs .216; oracle full error covariance
     estimated with true labels on 4/5 of the chars: .155 (2200 samples for 670 dims); eigenbasis slope/variance oracle .134; global slope b=.9/.8/.7: .373/.362/.350 vs .379.
   - per-row gain: scale-marginalised likelihood (prior sd .05-.4): .377-.3785 vs .3788.
   - multivariate / per-direction EB of the encoder residual: .14-.18 (full Wiener, cross-session cross-covariance), .19-.20 (per direction in the whitened
     signal basis) vs scalar EB .216: the shared residual is diffuse (top-direction gains only .2-.34).
   - oracle delta in the whitened signal basis (K=20/60/200): .26-.29, no better than the unit-basis delta.
   - full D x D linear map oracle .25; ENC2 predictions transferred as a residual from the source positions (no target-position grid) .26-.28;
     averaging final LLs of several self-trained runs: .350 for (CNN1-init + shift-ridge-init), no gain on top of the 3-way blend (.373 vs .379).
   - self-training on mice2 adds little (s4 .134 -> .150, peak .155 at round 2; s3 .190 -> .211; real: yardstick .365 -> .372).
6. DECISION (official OCF, 300 rows): Sinkhorn-argmax beats Hungarian in 3 of 4 proxies (+0.9, -0.5, +2.2, +1.4). Unconstrained MBR with the OCF utility matrix
   is +1.4 / +1.7 over Sinkhorn-argmax on the two mice1 proxies (and +1.7 on round-1's mice1 s4 LL), +0.3 / -0.2 on mice2. mbr_hung: -0.2, +2.6, -1.2, -0.3.
   Differences are within ~1 SE of a 300-row estimate; chosen: mice1 'mbr', mice2 Sinkhorn-argmax. NLL-calibrated Sinkhorn temperature: mice1 2.0 (both proxies,
   mean maxP - accuracy = -0.03 / -0.04), mice2 1.5 (both proxies, gap -0.02 / -0.06).

## Deliverables
/home/user/work/exp_t2b/t2_{mice1,mice2}.npz : LL (2748x2748 float32, rows = samples in cache order, cols = train char index), LL_init (before self-training),
ids, sample_ids (test_task2_pic{id}), assign (recommended: mice1 = MBR, mice2 = Sinkhorn-argmax), assign_sinkhorn_argmax, assign_mbr, assign_mbr_hung,
assign_hungarian, maxP (max Sinkhorn posterior at `temperature`), temperature (2.0 / 1.5), shift_dxdy (label-free session-5 position).
t2_mice1_2way.npz = earlier variant without ENC2 (CNN1 + shift-aware ridge). proxy_{mouse}_s{k}.npz / t2s_mice1_3_lf3.npz: proxy LLs (LL, LL0).
Regenerate: python final.py real mice1 ; python final.py real mice2   (needs exp_enc/pred_*.npz, exp_enc2/pred_*.npz + s5_*.npz, shiftpc.npy from mkshift.py);
python final.py proxy MOUSE S ; python evalp.py proxy_file.npz 300.

## Expected OCF (honest estimate)
mice1: proxies 54-56 with 3 source sessions; real session 5 has 4 sources and a central position, and agreement with the public release rose from .427
to .500 (their accuracy ~.56-.58). Expected accuracy .47-.54 -> OCF about 60 (range 56-64). Public solution: 67.
mice2: proxies 31.5-37.7; expected OCF about 35 (range 31-38). Public solution: 36.6-38.8 (their forecast).

## Honesty notes
- Yardstick looks at the public release (agreement only, never used as label/target): mice1 x3 (encoder-only .238 printed by shift1.py, 2-way .469, 3-way .500), mice2 x2 (encoder-only, 3-way .377).
  The 3-way blend was chosen on the mice1 s4 proxy before the real run; nothing was tuned on the yardstick.
- Tuned on mice1 s4 only: blend weights (0.5 / 0.25 / 0.25). mice1 s2 and mice2 s3 were run once with the frozen recipe. Self-training settings are exp_t2's.
- mice1 s4 proxy numbers come from t2s.py (same code path as final.py, target position passed as (3.27,-1.04)); the other three from final.py proxy.
- Not done: row-permutation control of the new code path (round-1 verifier did it for the shared self-training code); a CNN retrained without the held-out
  session (would make the proxies fully clean); OCF on more than 300 rows.
- Source-session positions are initialised from ENC2's labelled scan (SHIFTS.md v3) and re-estimated by the ridge's own labelled scan (they stay within ~0.5 px);
  from a zero start the alternation only moved ~0.4 px per iteration (blurred model), so the init matters.
