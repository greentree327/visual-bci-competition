# CPU encoding-model + empirical-Bayes pipeline (all three tasks, ~3.5 min on 4 CPUs)

`run_pipeline.py` goes from the official data to a valid `kaggle_submission.zip` with no GPU.

```bash
python eb_pipeline/run_pipeline.py --data <official_data> --font SourceHanSansSC-Regular.otf \
    --level1 eb_pipeline/level-1.txt --out out            # predict + package
python eb_pipeline/run_pipeline.py ... --out out --validate   # held-out proxies, official OCF scorer
```

Font: Source Han Sans SC Regular v2.005 (adobe-fonts/source-han-sans release 2.005R).
`level-1.txt`: Level-1 list of the Table of General Standard Chinese Characters (first 3,048 entries are used).

## What was measured (this is what the design is based on)

| Finding | Number |
|---|---|
| Official OCF, wrong (random) character vs truth | ~12 |
| Official OCF, correct character | 100 |
| Training glyph (anti-aliased gray) vs its own binarised self | ~70 -> always output crisp binary |
| Blurred correct glyph (sigma = 1 / 2 px) | 34 / 5 |
| Best single real character used as a constant answer | 14.2 |
| Score-optimised constant gray image | 15.0 |
| Share of contour energy at sigma = 1 / 2 / 4 | 87% / 13% / 1% |
| Response latency (no stimulus information before) | ~45 ms |
| Median split-half tuning reliability per unit (2-rep means) | ~0.05 |
| Gabor-energy ridge encoder, share of explainable tuning variance on held-out characters | ~76% (pixels only: ~48%) |
| File order / sample-id order / shared order across mice or sessions | no structure (tested) |

Consequence: the score is essentially identification accuracy (12 for a miss, 100 for a hit), hedged
or blurred outputs do not pay, and the three tasks differ only in how much evidence each sample carries.

## Held-out validation (official scorer, 250 samples each)

| Proxy | top-1 | OCF |
|---|---|---|
| Task 3 (hold out one repeat), mice1 s1 / s4 | 3.0% / 4.3% | 18.8 / 20.0 |
| Task 3, mice2 s1 / s4 | 1.9% / 2.1% | 17.3 / 17.3 |
| Task 2 (leave a whole session out, 4 trials), mice1 s1 / s4 | 7.9% / 19.2% | 22.1 / 36.9 |
| Task 2, mice2 s1 / s4 | 7.6% / 9.0% | 23.4 / 26.7 |

Task 1 cannot be validated with labels. Label-free split-half agreement (10 vs 10 trials, two independent
decodes) is 0.57-0.79 per session for mice1 and 0.21-0.31 for mice2.

## Things tried that did not help (so they are not in the pipeline)

* 5 ms / 25 ms time bins instead of 4 windows; noise whitening for Task 1 matching
* small CNN encoder with localized readouts (worse than Gabor ridge on 2,748 images)
* pretrained VGG19 / ResNet50 features as encoder inputs
* discriminative neural -> image-feature ridge decoder
* transductive day-alignment EM for Task 2 (affine, ridge refit, self-template update): +0 to +2 points top-1
* cross-session pooling for Task 1: only helps if the sample linkage is already known
