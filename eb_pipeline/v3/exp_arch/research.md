# Decoding methods survey for spikes -> glyph identity (2026-12-22)

Regime: 134 / 78 units, 250 ms, 4 repeats per glyph per session, closed set of 2,748 known binary glyphs, per-session retinal shift,
glyph explains ~2.4% of single-trial feature variance. Everything is noise-limited, not capacity-limited.
Refs marked (s) were confirmed by a web search today; the others are cited from memory - check before quoting.
"Arm" = tested in the bake-off kernel siclink-enc-arch-1 (see results.md).

## A. Contrastive retrieval (what dec.py already is)
1. Brain -> image-embedding dual encoder (MindEye, NICE, VNA). Idea: InfoNCE between neural embedding and image embedding, retrieval by cosine.
   Fit: this is the right family for a closed set; MindEye's own ablations say the gains come from a big MLP + mixup-contrastive (BiMixCo) and
   soft targets, not from exotic backbones. Their data: thousands of voxels, 3 repeats, 90%+ retrieval - far higher SNR than ours.
   NICE reaches only 15.6% top-1 of 200 with EEG, with 4 repeats per training image: low-SNR retrieval is hard everywhere.
   Refs: Scotti et al. NeurIPS 2023 arXiv 2305.18274 (s); Song et al. ICLR 2024 arXiv 2308.13234 (s); VNA arXiv 2511.04096 (s, spikes, mouse + macaque).
2. Supervised contrastive / trial-pair (siamese) loss. Idea: pull embeddings of two trials of the same stimulus together (also across sessions).
   Fit: 3 train trials x 4 sessions give 66 positive pairs per glyph instead of 12 trial-glyph pairs; forces the embedding to keep only repeatable
   signal. Risk: the glyph CNN already supplies a noise-free target, so the pair term may be redundant. -> Arm D.
   Refs: Khosla et al. NeurIPS 2020 arXiv 2004.11362; CEBRA, Schneider, Lee, Mathis, Nature 2023 (s) (label-conditioned contrastive, decodes
   natural-movie frames from Neuropixels V1); Wang et al. arXiv 2305.11953 (s) (cross-modal contrastive, V1 spikes vs movie).
3. CEBRA as such. Fit: a small conv encoder + InfoNCE with label-defined positives = item 2 without the image tower; no reason to expect more
   than Arm D, and it has no way to use the known glyph images. Not tested separately.

## B. Using the training trials of the SAME glyph at test time (the lever I rate highest)
4. Prototype / matching networks. Idea: score a query against class prototypes computed from support examples, in a learned metric space.
   Fit: Task 3 is exactly few-shot with 3-4 support trials per class in the same session; dec.py never shows the model the candidate's own
   trials at test time, while the closed-set pipeline (8% / 4%) does, through empirical-Bayes templates. A learned metric on templates plus the
   glyph CNN as a prior is the neural version of that blend. -> Arms E (MLP metric + CNN prior), G (plus other-session templates), F (linear).
   Refs: Snell et al. NeurIPS 2017 arXiv 1703.05175; Vinyals et al. 2016 arXiv 1606.04080.
5. LDA / nearest shrunken centroid / learned Mahalanobis. Idea: linear map + distance to shrunken class means.
   Fit: the strong classical baseline for few trials per class and near-Gaussian features; Stringer et al. show linear decoders reach the
   information limit in mouse V1 for simple stimuli. FINDINGS already has full-covariance Gaussian likelihood; F is its discriminatively
   trained version. Refs: Tibshirani et al. PNAS 2002; Stringer, Michaelos, Pachitariu, Cell 2021 / bioRxiv 679324 (s).
6. Cross-attention between trial and candidate response (learned likelihood ratio). Fit: more expressive than 4 but with 2.4% signal variance
   a bilinear / embedding form should capture nearly everything; left as the next step if E beats R clearly.

## C. Encoder architectures
7. Spike-token transformers (POYO: one token per spike + PerceiverIO; NDT2/NDT3: space-time patches, multi-session pretraining).
   Fit: their gains come from pooling 100+ hours over many sessions and from long continuous behaviour; here there are 11k trials of
   250 ms per session and no pretraining corpus of mouse V1 static-image spikes. Fine timing is not the bottleneck (5 ms bins are worse than
   42 ms). A small unit-token transformer is the honest test. -> Arms C_tfu, C_tfs.
   Refs: Azabou et al. NeurIPS 2023 arXiv 2310.16046 (s); Ye et al. NeurIPS 2023 bioRxiv 2023.09.18.558113 (s); NDT3 Ye et al. 2024.
8. Temporal conv / GRU over unit x time (EEGNet-style, CEBRA's offset models). Fit: shares weights over time, so fewer parameters than an MLP on
   fine bins, but latency is fixed to stimulus onset, so translation invariance in time buys little. -> Arm B.
9. Factorised (low-rank) readout: unit embedding x shared temporal basis. Idea from encoding models ("what/where" readouts).
   Fit: cuts first-layer parameters ~5-10x, a direct attack on the fine-bin overfitting seen in fin1. -> Arm A.
   Refs: Klindt et al. NeurIPS 2017 arXiv 1711.02653; Lurz et al. ICLR 2021.

## D. Inverting an encoder (generative / Bayesian decoding)
10. Likelihood under an image -> response encoder over the candidate set. This IS the existing closed-set pipeline; with a closed set it is
    exact Bayesian decoding and needs no gradient inversion.
11. Gradient / diffusion inversion with an image prior (Bauer et al. eLife 2025 (s); energy-guided diffusion, Pierzchlewicz et al. 2023; MEIcoder
    arXiv 2510.20762 (s), which claims an edge with few neurons). Fit: only useful for open-set reconstruction; with all 2,748 candidates known,
    enumerating them dominates any optimiser. Not tested. (dec.py's pixel head < 1% agrees.)

## E. Training tricks for the noise-limited regime
12. Mixup / trial averaging as augmentation (BiMixCo; dec.py "mix"). Already in; fin1 showed augmentation is worth 2-3x.
13. Mean teacher / self-distillation / soft targets from an ensemble. Idea: train a student on the ensemble's soft posterior.
    Fit: plausible +5-10% relative (it is how an 8-model ensemble's gain is folded into one model); costs a second training round, so it should
    be applied to the winning arm, not benchmarked on every arm. Refs: Tarvainen & Valpola 2017 arXiv 1703.01780; Furlanello et al. 2018.
14. Transductive use of the unlabelled test trials (pseudo-labels, Sinkhorn balance). Already exploited by the pipeline; orthogonal to architecture.

## Shortlist and expectation
- Most promising: 4 (E, G) > 5 (F) > 2 (D) > 9 (A) > 13 (distil the winner). Least: 7, 11.
- Honest expectation: no architecture will move single-trial top-1 by a large factor. The ceiling analysis in FINDINGS (perfect templates give
  ~17% / ~7%) bounds every method that scores one 250 ms trial; architectures change how close we get and how well the scores combine.
- Owner's question "is the U-Net / CNN inefficient?": the image-side network is not the bottleneck; the spike side is, and it is limited by
  trials per glyph. The bake-off tests exactly that claim.
