# SiClink Mouse Visual Reconstruction: DDPM Baseline

We built this reference baseline for participants in the [SiClink Mouse Visual Reconstruction BCI Competition](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge) on Kaggle. Given spikes recorded from a mouse's visual cortex, the model predicts a 64 × 64 grayscale image of the Chinese character shown to the mouse.

The code shows how to turn spike recordings into model inputs, train a spike-conditioned denoising diffusion probabilistic model (DDPM), and generate predictions for all three competition tasks. The DDPM is a starting point, not a required architecture.

[Competition data and submission instructions](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/data) · [Dataset card on Hugging Face](https://huggingface.co/datasets/SiClink/mouse-visual-cortex-spiking-responses-to-chinese-characters)

![Inference diagram showing spike events converted to 50 ms counts and encoded to condition 64 reverse diffusion steps from Gaussian noise to a reconstructed Chinese character.](assets/ddpm-inference.png)

*Inference schematic. The spike and noise inputs are illustrative. The character tile shows a saved prediction from the released baseline.*

## Official Dataset

Download the [competition dataset on Kaggle](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/data) and extract it so `data/catalog.json` exists. If you keep the files elsewhere, pass the directory containing `catalog.json` to `--data`.

## 1. Train and run the baseline

Run these commands from the repository root. The scripts use CUDA when available and otherwise run on CPU.

```bash
python -m pip install -r example/requirements.txt
python -m example.train --data data --output runs_full --epochs 10
python -m example.predict --data data --checkpoints runs_full --output submission
```

Training saves the final weights in `runs_full/`. Prediction writes one PNG per sample in `submission/task1/`, `submission/task2/`, and `submission/task3/` and creates `submission.zip`. Choose a fresh `--output` path when rerunning prediction.

**Submitting to Kaggle:** `submission.zip` contains the predicted images and is not ready to upload. Use `convert_to_kaggle.py` from the [competition Data page](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/data) to convert it to `kaggle_submission.zip`. Upload **`kaggle_submission.zip`**, not the image archive.

To run only the cross-day task for one mouse, train its pooled checkpoint and use it for prediction.

```bash
python -m example.train --data data --output runs_full/task2_mice1 \
  --task task2 --groups mice1/across_sessions
python -m example.predict --data data --checkpoints runs_full/task2_mice1 \
  --output submission/task2_mice1 --task task2 --mouse mice1
```

This single-task example writes PNGs to `submission/task2_mice1/task2/`. It does not produce a competition submission. For a full submission, run the unfiltered training and prediction commands above on the full competition dataset, then convert the image archive.

## 2. Turn spike events into model inputs

Each spike event has a unit index and a time relative to stimulus onset. [`load_blocks()`](src/dataloader.py) groups the records by mouse and recording session. Each block also marks which trials belong to each sample.

1. Split each 250 ms trial into five 50 ms bins.
2. Count every spike for each unit in each bin.
3. Average the count grids across the trials belonging to the same sample. A single-trial sample keeps its original counts.
4. Flatten the unit-by-bin grid into a vector with `n_units × 5` features. Use these features in both training and inference.

Inspect the count grid and target image for the first training sample in one block.

```python
from src.dataloader import load_blocks, load_images
from src.spike_counts import count_spikes

root = "data"
block = load_blocks(root, split="train")[0]
counts = count_spikes(block, bin_ms=50)
spike_grid = counts[0].reshape(block.n_units, 5)
glyph = load_images(root)[block.targets[0]]

print(spike_grid.shape, glyph.shape)  # (n_units, 5), (64, 64)
```

The DDPM uses the event counts returned by [`count_spikes()`](src/spike_counts.py). For viewing individual trials, [`load_dataset()`](src/dataloader.py) also provides binary spike occupancy in 1 ms bins by default.

## 3. Train the conditional denoiser

[`example/train.py`](example/train.py) pairs each training count vector with its 64×64 target glyph. It holds out about 10% of distinct target images for validation, keeping all trials of each image in the same split. The script rescales target pixels from `[0, 255]` to `[-1, 1]`.

For each example, the training loop samples a diffusion timestep and adds Gaussian noise to the target using a cosine schedule. In [`example/model.py`](example/model.py), the spike encoder applies `log1p` to the counts and maps them to an embedding. The denoiser uses that embedding together with the timestep embedding to predict the DDPM velocity for the noisy image. Training drops the spike condition with probability 0.1 so the same denoiser can also make unconditional predictions. The script saves the final exponential moving average (EMA) weights.

## 4. Reconstruct an image from noise

[`example/predict.py`](example/predict.py) computes the same spike features for each test sample, then loads a checkpoint by task.

| Task | Checkpoint under `runs_full/` |
| --- | --- |
| Task 1 or 3, within-session | `<mouse>/<session>.pt` |
| Task 2, cross-day | `<mouse>/across_sessions.pt`, trained on that mouse's pooled training sessions |

1. Start each sample with a 64×64 image of Gaussian noise.
2. Keep the spike count vector fixed throughout all 64 reverse steps. At each step, the sampler combines the denoiser’s conditional and unconditional velocity predictions using classifier-free guidance with a scale of 1.5. `DDPMScheduler.step()` uses the guided prediction to update the image.
3. Map the final image to `[0, 1]` and save a grayscale PNG named after its sample ID. Repeated trials feed one condition vector and produce one image per sample.

See the [competition tasks](BACKGROUND_AND_TASKS.md), [local OCF scoring guide](SCORING.md), and [original DDPM paper](https://arxiv.org/abs/2006.11239) for more detail.

## License

The [SiClink code license](LICENSE) lets you run and modify the baseline locally for non-commercial research and publish your findings without entering the competition. Commercial use or redistribution of the code, including modified copies, requires separate permission from SiClink.

The code license does not cover the data. For recordings and stimulus images obtained from Hugging Face, see the [dataset terms](https://huggingface.co/datasets/SiClink/mouse-visual-cortex-spiking-responses-to-chinese-characters/blob/main/LICENSE). For the participant package and data distributed on Kaggle, code sharing between entrants, and competition submissions, see the [official competition rules](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules).
